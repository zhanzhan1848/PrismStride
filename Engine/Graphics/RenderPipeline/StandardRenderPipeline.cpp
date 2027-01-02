#include "Graphics/Utilities/CPUStallAudit.h"
#include "JobSystem/JobSystem.h"
#include "Graphics/Animation/SkinningPass.h"
#include "Graphics/Utilities/GeometryBVHStore.h"
#include "Graphics/RenderPipeline/Modules/ExperimentalSAHWitness.h"
#include "Graphics/RenderGraph/P0GraphAudit.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "Graphics/RenderPipeline/PassChainCapture.h"
#include "Graphics/Scene/WorldSurfaceGeometry.h"
#include "Graphics/Scene/WorldLightGrid.h"
#include "StandardRenderPipeline.h"
#include "Graphics/Utilities/GeometryFirstHit.h"
#include <atomic>
#include <cmath>
#include <exception>
#include "Graphics/Fluid/OceanMesh.h"
#include "Graphics/Lumen/DDGIFitGrid.h"
#include "Graphics/Lumen/SurfaceTransport.h"
#include "Graphics/RenderPipeline/RenderPasses/ForwardPass.h"
#include "Graphics/RenderPipeline/RenderPasses/PostProcess/SSAOPass.h"
#include "Graphics/RenderPipeline/RenderPasses/PostProcess/BloomPass.h"
#include "Graphics/RenderPipeline/RenderPasses/PostProcess/ToneMappingPass.h"
#include "Graphics/RenderPipeline/RenderPasses/PostProcess/HZBPass.h"
#include "Graphics/RenderPipeline/RenderPasses/PostProcess/VelocityPass.h"
#include "Graphics/RenderPipeline/RenderPasses/PostProcess/LumenSSGIDawnPass.h"
#include "Graphics/RenderPipeline/RenderPasses/PostProcess/SSRPass.h"
#include "Graphics/RenderPipeline/RenderPasses/PostProcess/TAAPass.h"
#include "Graphics/RenderScene.h"
#include "Graphics/Scene/WorldSunBounds.h"
#include "Graphics/RenderView.h"

#include "Graphics/RHI/Core/RHICommand.h"
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#endif
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RHI/Core/CardSurfaceIdentity.h"
#include "Graphics/RHI/Core/RHIGpuMesh.h"  // T4.3: detail-SDF slot selection
#include "Graphics/Nanite/GPUDrivenDrawPipeline.h"
#include "Graphics/Nanite/GeometryUpload.h"
#include "Graphics/Nanite/GPUCullingPipeline.h"
#include "Graphics/Nanite/NaniteStreamingManager.h"
#include "Graphics/Nanite/NaniteResourceManager.h"
#include "Graphics/Nanite/DepthHistoryManager.h"
#include "Graphics/Nanite/ColorHistoryManager.h"
#include "Graphics/Nanite/HZBSystem.h"
#include "Graphics/Nanite/GlobalSDF.h"
#include "Graphics/Nanite/OfflineSDFMerger.h"
#include "Graphics/Nanite/PlacementSdfDiscovery.h"
#include "Graphics/PCG/GPU/GPUMesher.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/Baking/LightmapSceneCollector.h"
#include "Graphics/Scene/CameraSyncSystem.h"
#include "Content/ContentToEngine.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include "Components/Entity.h"
#include "Components/Transform.h"
#include "Components/Light.h"
#include "Components/Cluster.h"
#include "EngineAPI/GameEntity.h"
#include "EngineAPI/GameEntity_impl.h"
#include "EngineAPI/LightComponent.h"
#include "Components/Material.h"
#include <iostream>
#include <chrono>
#include <cstring>
#include <thread>
#include "Graphics/Utils/ShaderRegistry.h"
#include <fstream>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics {

// Lightmap UV pre-pass 的重绘匹配 view-projection（2026-10-20 近场覆盖根因）。
// GBuffer 深度由 GPUDrivenDraw 按实例矩阵三段式 GPU 链光栅化（world→view→proj，
// FMA 收缩），UV pre-pass 用 CPU 烘焙世界坐标 + CPU 段拼 (proj*view)——两条链的
// 浮点结合序差异在近场（深度梯度大）超出 LessEqual 等值容差、远场容差内通过
// （取证：PRIMAL_LIGHTMAP_DEPTHALWAYS=1 时覆盖 100%，几何绘制无缺失； Vulkan
// slope-scaled depthBias 对 D32_Float 按 ULP 缩放，实测 0.05~0.2 档全无效）。
// 修复 = 重绘 VP 的 z 行按 (1-eps) 收缩——重绘面整体向相机侧推 eps 相对深度，
// 亚像素级链差全过、真实遮挡（>eps 相对深度差）仍被拒。PRIMAL_LIGHTMAP_ZEPS
// 可调（默认 1e-3；近 z~0.01 档 ≈ 1e-5 NDC ≈ 亚毫米，遮挡安全）。
static math::m4x4 LightmapUvPassViewProjection(const math::m4x4& proj, const math::m4x4& view) {
    math::m4x4 vp = proj * view;
    static const f32 zScale = [] {
        if (const char* e = std::getenv("PRIMAL_LIGHTMAP_ZEPS")) {
            const f32 v = (f32)std::atof(e);
            if (v >= 0.0f && v < 0.1f) return 1.0f - v;
        }
        return 1.0f - 1e-3f;
    }();
    // 列主主序：clip.z = Σ columns[i].z × v[i]，缩放 z 行即缩放 clip.z。
    math::set_elem(vp, 0, 2, math::elem(vp, 0, 2) * zScale);
    math::set_elem(vp, 1, 2, math::elem(vp, 1, 2) * zScale);
    math::set_elem(vp, 2, 2, math::elem(vp, 2, 2) * zScale);
    math::set_elem(vp, 3, 2, math::elem(vp, 3, 2) * zScale);
    // Y 翻转（2026-10-20 镜像定罪修复）：实测 uv_rt 与 GBuffer 互为垂直
    // 镜像（UVMIRROR：direct MAD 0.047 vs mirrored 0.0024，深度对图目视
    // 定案）——主链光栅化朝向与 GBuffer 存储相差一个 Y。UV pre-pass 以
    // clip.y 取反对齐：深度测试与颜色写入同时归位（cull=None，绕序翻转
    // 无副作用）。PRIMAL_LIGHTMAP_NOYFLIP=1 可关闭作 A/B。
    if (!std::getenv("PRIMAL_LIGHTMAP_NOYFLIP")) {
        math::set_elem(vp, 0, 1, -math::elem(vp, 0, 1));
        math::set_elem(vp, 1, 1, -math::elem(vp, 1, 1));
        math::set_elem(vp, 2, 1, -math::elem(vp, 2, 1));
        math::set_elem(vp, 3, 1, -math::elem(vp, 3, 1));
    }
    return vp;
}

// A4 (T0.4): pack the real scene light list into SurfaceCacheFrameData so the
// Surface Cache LightEval uploads per-slot type/position/radius (keeps the
// point-light path alive). Leaves sc_light_count == 0 when the scene has no
// lights — the pass then falls back to its legacy single directional slot.
// C2.1 (2026-09-10): the deferred screen path multiplies direct light by
// DIRECT_INTENSITY (20.0 — DeferredLighting.frag / DeferredLighting.metal /
// EngineTest DeferredLighting.metal gpuDriven, kept in sync). The SC atlas
// must live in the SAME units, otherwise its sunlit texels sit 20× below the
// visible surface radiance and every probe bounce reads a 1/20-bright world —
// measured as the multi-bounce supply collapse (interior GI 0.7-1.4 vs UE
// 8.9-59.5, SC atlas max texel lum 1.6 vs expected ~13). A/B:
// PRIMAL_SC_DIRECT_SCALE (default follows the shader constant).
static f32 SCDirectIntensityScale() {
    static const f32 scale = [] {
        if (const char* e = std::getenv("PRIMAL_SC_DIRECT_SCALE")) {
            const f32 v = (f32)std::atof(e);
            if (v >= 0.0f && v <= 1000.0f) return v;
        }
        return 50.0f;   // 2026-09-10 十七: 同步 DIRECT_INTENSITY 20→50（C2.1 单位统一）
    }();
    return scale;
}

// Only bypass GI and tone mapping for diagnostics produced by this shader.
static bool BlitRawLightingDebug(rhi::RHIPlatform platform, bool worldLights) {
    const char* view = std::getenv("PRIMAL_LIGHTING_DEBUG");
    if (!view) return false;
    if (std::strcmp(view, "normal") == 0 || std::strcmp(view, "albedo") == 0) {
        return platform == rhi::RHIPlatform::Vulkan ||
               (worldLights && (platform == rhi::RHIPlatform::Metal || platform == rhi::RHIPlatform::D3D12));
    }
    return platform == rhi::RHIPlatform::Vulkan &&
           (std::strcmp(view, "ndotl") == 0 || std::strcmp(view, "shadow") == 0);
}

void StandardRenderPipeline::SetSceneAmbient(math::v3 color, float intensity) {
    // The editor's neutral ambient (.05 linear grey at unit intensity)
    // preserves the existing GI calibration. An HDR sky has its own radiance.
    constexpr float neutral = 0.05f;
    const float gain = std::max(0.f, intensity) / neutral;
    const math::v3 scale{std::max(0.f, color.x) * gain,
                         std::max(0.f, color.y) * gain,
                         std::max(0.f, color.z) * gain};
    if (diffuse_sky_cleared_ && (scale.x != scene_ambient_scale_.x ||
        scale.y != scene_ambient_scale_.y || scale.z != scene_ambient_scale_.z))
        gi_history_dirty_ = true;
    scene_ambient_scale_ = scale;
}

void StandardRenderPipeline::CaptureWorldLights(const RenderScene& scene) {
    if (!world_lights_enabled_) return;
    auto records = PackWorldLights(scene.CopyLights(), SCDirectIntensityScale());
    // ECS storage may reorder the same live lights after a swap-remove.
    // Canonical ordering keeps identical snapshots from resetting GI history.
    std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
        if (a.identity[0] != b.identity[0]) return a.identity[0] < b.identity[0];
        return std::memcmp(&a, &b, sizeof(a)) < 0;
    });
    const bool changed = records.size() != world_light_records_.size() ||
        (!records.empty() && std::memcmp(records.data(), world_light_records_.data(),
                                         records.size() * sizeof(WorldLightRecord)) != 0);
    if (changed) {
        world_light_records_ = std::move(records);
        gi_history_dirty_ = true;
    }
}

// Limit reuse to a continuous, layout-preserving edit. PreviousTransforms
// rejects missed uploads, activation of reserved instances and stale poses.
// Large movers and teleports still need the global convergence boost.
static bool LocalProbeMotion(const RenderSceneSnapshot& scene,
                             const std::array<u64, 4>& previousPose, float spacing) {
    const auto previous = scene.PreviousTransforms(previousPose);
    if (previous.empty() || !(spacing > 0.f) || !std::isfinite(spacing)) return false;
    const auto instances = scene.ActiveInstances();
    size_t index = 0;
    for (const auto& range : scene.ChangedInstances()) {
        if (range.count > previous.size() - index) return false;
        for (u32 i = 0; i < range.count; ++i) {
            const auto& before = previous[index++];
            const auto& after = instances[range.first + i];
            if (!(before.bounds_radius > 0.f && before.bounds_radius <= spacing &&
                  after.bounds_radius > 0.f && after.bounds_radius <= spacing &&
                  rhi::math::LengthSquared(after.bounds_center - before.bounds_center) <= spacing * spacing))
                return false;
        }
    }
    return index == previous.size();
}

void StandardRenderPipeline::ResetScreenSpaceGIHistory() {
    if (ssgi_pass_) ssgi_pass_->InvalidateHistory();
    if (screen_probe_pass_ && screen_probe_pass_->IsInitialized())
        screen_probe_pass_->RequestTemporalReset();
}

void StandardRenderPipeline::AdvanceGIBudgets() {
    gi_governor_.RecordFrame();
    cpu_stall_audit::GovernorScale(gi_governor_.Scale());
    if (ddgi_pass_ && ddgi_pass_->IsInitialized())
        ddgi_pass_->SetMaxProbesPerFrame(GIAdaptiveGovernor::ScaleBudget(gi_base_probe_budget_, gi_governor_.Scale()));
    if (surface_cache_pass_ && surface_cache_pass_->IsInitialized())
        surface_cache_pass_->SetPageBudget(GIAdaptiveGovernor::ScaleBudget(gi_base_page_budget_, gi_governor_.Scale()));
}

void StandardRenderPipeline::RefreshLightingHistory() {
    if (gi_history_dirty_) {
        gi_history_dirty_ = false;
        ++lighting_revision_;
        world_bounce_reference_.Invalidate();
        const u32 now = static_cast<u32>(frameCount_);
        if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
            for (u32 vi=0; vi<ddgi_volume_count_; ++vi)
                if (ddgi_volumes_[vi]) ddgi_volumes_[vi]->NotifyLightingChanged(now);
        }
        if (surface_cache_pass_ && surface_cache_pass_->IsInitialized()) {
            if (world_lights_enabled_) surface_cache_pass_->RequestWorldLightRefresh();
            else surface_cache_pass_->RequestTileValidityReset();
            surface_cache_pass_->SetPageBudget(0u);   // 一帧页预算拉满
        }
        ResetScreenSpaceGIHistory();
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[GIHistory] lighting changed — DDGI boost+alpha-hold, SC tile"
               " reset+full page budget, screen-space GI reset at frame " << now
            << std::endl;
    }
}

// The Vulkan world-screen shader computes visibility per light, including
// exact tracing on cache misses. Without an atlas neither it nor world
// Surface Cache uses legacy PCSS. Keep the maps for all other consumers.
bool StandardRenderPipeline::NeedsShadowCascades(u32 slot) const {
    if (!UsesWorldSurfaceMaterials() || !WorldGIReady() || world_shadow_pages_ || debug_view_ ||
        !deferred_module_->UsesWorldShadowQueriesOnly() ||
        !settings_.quality.IsPassEnabled(RenderPassID::DeferredLighting) ||
        deferred_module_->GetOutputTexture(slot % 3) == rhi::handles::INVALID_RESOURCE ||
        shadow_module_->IsVSMEnabled() || (froxel_fog_pass_ && froxel_fog_pass_->IsInitialized()) ||
        (volume_pass_ && volume_pass_->IsInitialized())) return true;

    for (auto name : {"PRIMAL_SHADOW_VIS_DEBUG", "PRIMAL_LIGHTING_DEBUG", "PRIMAL_DUMP_MATRIX",
                      "PRIMAL_SHADOW_CULL_DIAG", "PRIMAL_SHADOW_NO_CULL", "PRIMAL_SHADOW_WHITE",
                      "PRIMAL_SHADOW_DBG_DEPTH", "PRIMAL_SHADOW_DBG_RECV", "PRIMAL_SHADOW_DBG_HARD",
                      "PRIMAL_SHADOW_DBG_BLOCKER", "PRIMAL_SHADOW_DBG_NORMAL", "GI_LADDER_DUMP",
                      "PRIMAL_VK_BOUNCE_KEEP_PRODUCERS", "SC_DUMP_CARDS", "DDGI_DUMP"})
        if (std::getenv(name)) return true;
    if (std::getenv("LUMEN_COMPARE_DIR")) {
        for (auto pass : {"SurfaceCache.Shadow", "Shadow.Order", "WorldSunDepth", "ShadowFilter", "ShadowMomentsBlur"})
            if (lumencompare::Selected(pass)) return true;
        for (u32 c = 0; c < 4; ++c)
            for (auto prefix : {"ShadowCulling_C", "ShadowRaster_C", "ShadowBlit_C"})
                if (lumencompare::Selected(prefix + std::to_string(c))) return true;
    }
    // A later change to a consumer (e.g. fog) must not resurrect old slot depths.
    shadow_module_->InvalidateCascades();
    return false;
}

u32 StandardRenderPipeline::SelectWorldSun(math::v3& direction, ShadowMapInputs& shadow, u32 slot) const {
    u32 chosen = ~u32(0);
    if (!world_shadow_pages_ || !scene_snapshot_ || scene_snapshot_->NeedsFullRebuild()) return chosen;
    auto& draw = nanite::GPUDrivenDrawPipeline::Get();
    if (!draw.TryUpdateGeometryData(*scene_snapshot_)) return chosen;
    if (!draw.CanSupplyShadowDepth(scene_snapshot_->GetClusterRefCount())) return chosen;
    for (u32 i=0; i<world_light_records_.size(); ++i) {
        const auto& light = world_light_records_[i];
        const auto d = math::v3{light.direction_outer.x, light.direction_outer.y, light.direction_outer.z};
        if (light.identity[1] == 0 && light.identity[2] && light.color_intensity.w > 0.f &&
            rhi::math::Dot(d,d) > 1e-12f &&
            (chosen == ~u32(0) || light.identity[0] < world_light_records_[chosen].identity[0])) {
            chosen = i;
            direction = rhi::math::Normalize(d);
        }
    }
    if (chosen != ~u32(0)) {
        shadow.refresh_world_depth = true;
        shadow.world_sun_id = world_light_records_[chosen].identity[0];
        if (surface_cache_pass_ && sc_registration_done_) {
            const auto view = surface_cache_pass_->GetGeometryWitnessView(slot);
            if (view.ready) {
                shadow.world_geometry_digest = view.source_digest;
                shadow.world_scene_epoch = surface_scene_epoch_;
            }
        }
    }
    return chosen;
}

// Reuse one immutable upload across all probe volumes and subsequent sky cuts.
static constexpr u64 kRadianceZeroBytes = 1024 * 1024;

bool StandardRenderPipeline::PrepareWorldLighting(const WorldLightBinding& binding, u32 slot) {
    using namespace rhi;
    if (!world_lights_enabled_) return true;
    if ((borrowed_light_slots_ || (batch_main_view_ && world_shadow_pages_)) &&
        (binding.slot != slot || binding.table == handles::INVALID_RESOURCE || binding.table_bytes < 16 ||
         (device_->GetPlatform() == RHIPlatform::Metal && binding.metal_meta == handles::INVALID_RESOURCE)))
        return false;

    const auto scale = binding.procedural_sky_scale;
    const bool active = binding.sky_samples || scale.x > 0.f || scale.y > 0.f || scale.z > 0.f;
    if (world_sky_active_ && !active) {
        if (radiance_zeros_ == handles::INVALID_RESOURCE) {
            BufferDesc desc{};
            desc.name = "WorldLighting.RadianceZeros";
            desc.size = kRadianceZeroBytes;
            desc.type = BufferType::Structured;
            desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
            desc.bindFlags = static_cast<u32>(BufferUsageFlags::TransferSrc);
            const auto zeros = device_->CreateBuffer(desc);
            if (zeros == handles::INVALID_RESOURCE) return false;
            auto* mapped = device_->MapBuffer(zeros);
            if (!mapped) {
                device_->DestroyBuffer(zeros);
                return false;
            }
            std::memset(mapped, 0, desc.size);
            device_->UnmapBuffer(zeros);
            radiance_zeros_ = zeros;
        }
        sky_reset_pending_ = true;
        if (screen_probe_pass_) screen_probe_pass_->InvalidateCascadeRadiance();
    }
    world_sky_active_ = active;
    return true;
}

void StandardRenderPipeline::RecordWorldLightingInputs(RHICommandBuffer* cmd) {
    using namespace rhi;
    if (!world_lights_enabled_) return;
    cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::VertexShader | PipelineStage::FragmentShader | PipelineStage::ComputeShader,
                       AccessFlag::HostWrite, AccessFlag::ShaderRead | AccessFlag::UniformRead);
    if (!sky_reset_pending_) return;

    // Before the first graph consumer, retire old sky energy on the graphics
    // queue. Preserve depth, relocation and visibility. Live lights and mesh
    // emitters still run through the usual trace, injection and gather passes.
    cmd->MemoryBarrier(PipelineStage::AllCommands | PipelineStage::Host, PipelineStage::Transfer,
                       AccessFlag::MemoryRead | AccessFlag::MemoryWrite | AccessFlag::HostWrite,
                       AccessFlag::TransferRead | AccessFlag::TransferWrite);
    const auto clear = [&](ResourceHandle dst, u64 bytes) {
        for (u64 offset = 0; offset < bytes; offset += kRadianceZeroBytes)
            cmd->CopyBuffer(radiance_zeros_, dst, 0, offset, std::min(bytes - offset, kRadianceZeroBytes));
    };
    for (u32 i = 0; i < ddgi_volume_count_; ++i) {
        const auto& volume = *ddgi_volumes_[i];
        for (u32 slot = 0; slot < 3; ++slot)
            clear(volume.GetIrradianceBufferBySlot(slot), volume.IrradianceBufferBytes());
    }
    for (u32 i = 0; i < wrc_volume_count_; ++i) {
        const auto& cache = *wrc_volumes_[i];
        clear(cache.GetProbeDataBuffer(), u64(cache.GetProbeCountTotal()) * lumen::kWRCProbeStrideU32 * sizeof(u32));
    }
    cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader | PipelineStage::FragmentShader | PipelineStage::Transfer,
                       AccessFlag::TransferWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite | AccessFlag::TransferRead | AccessFlag::TransferWrite);
    recorded_sky_reset_ = true;
    sky_reset_pending_ = false;
}

WorldLightBinding StandardRenderPipeline::UploadWorldLights(rendergraph::RenderGraph& graph, u32 index, PointCellBuild* pointBuild,
                                                            u32 sun_index, const ShadowMapOutputs& shadows) {
    using namespace rhi;
    WorldLightBinding frame{};
    if (!world_lights_enabled_ || index >= world_light_slots_.size()) return frame;
    auto& slot = world_light_slots_[index];
    const auto& fences = device_->FrameSlotCompletions();
    // Render waits for its own command to complete. The borrowed-command entry
    // relies on the host publishing the completion for this actual slot.
    if (slot.external && !fences.CanReuse(index, slot.completion)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] in-flight slot " << index;
        return frame;
    }

    const u64 bytes = 16 + world_light_records_.size() * sizeof(WorldLightRecord);
    // Vulkan guarantees 128 MiB per storage-buffer range; avoid issuing an
    // invalid descriptor even on a minimum-limit device.
    if (bytes > 128ull * 1024 * 1024) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] snapshot exceeds storage range: " << bytes;
        return frame;
    }
    const u64 allocBytes = std::max<u64>(bytes, 512);
    if (slot.capacity < allocBytes) {
        BufferDesc desc{};
        desc.size = allocBytes;
        desc.type = BufferType::Structured;
        desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
        desc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        auto replacement = device_->CreateBuffer(desc);
        if (replacement == handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] allocation failed: " << allocBytes;
            return frame;
        }
        if (slot.table != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.table);
        slot.table = replacement;
        slot.capacity = allocBytes;
    }
    bool geometryReady = false;
    u64 rasterGeometryDigest=0;
    if (sc_registration_done_ && surface_cache_pass_ && scene_snapshot_ &&
        !scene_snapshot_->NeedsFullRebuild() && surface_cache_pass_->PrepareGeometryConsumer(index)) {
        const auto geometry = surface_cache_pass_->GetGeometryWitnessView(index);
        geometryReady = geometry.ready && geometry.source_digest != 0;
        rasterGeometryDigest=geometry.source_digest;
        if (geometryReady) {
            std::copy_n(geometry.buffers, 4, frame.geometry.begin());
            std::copy_n(geometry.sizes, 4, frame.geometry_bytes.begin());
        }
    }
    auto& surfaceDraw=nanite::GPUDrivenDrawPipeline::Get();
    if (world_bounce_reference_.ReusesStaticInputs() && geometryReady) {
        frame.scene_epoch = surface_scene_epoch_;
        if (world_bounce_material_signature_) frame.immutable_material = surfaceDraw.GetMaterialDataBuffer();
    }
    frame.surface_table = frame.surface_geometry = slot.table;
    frame.surface_table_bytes = frame.surface_geometry_bytes = 16;
    const auto& surfaceWords = surface_uv_.words;
    if (surfaceDraw.HasWorldSurfaceMaterials() && geometryReady) {
        const auto enabled = [](const char* key, bool fallback = false) {
            const auto* value = std::getenv(key);
            return value ? std::strcmp(value, "1") == 0 : fallback;
        };
        static const bool cache = enabled("PRIMAL_STATIC_UV_CACHE", true);
        static const bool verify = enabled("PRIMAL_STATIC_UV_VERIFY");
        static const bool trace = enabled("PRIMAL_P0_STATS");
        const bool cacheUV = cache && device_->GetPlatform() == RHIPlatform::Vulkan;
        const auto table = surfaceDraw.GetWorldSurfaceTable();
        using Clock = std::chrono::steady_clock;
        double buildMs = 0;
        bool verified = false;
        if (surface_geometry_epoch_ != surface_scene_epoch_ || surface_geometry_table_ != table) {
            const auto build = [&](WorldPrimitiveUV& data, bool reuse) {
                return BuildWorldSurfaceGeometry(*scene_snapshot_, mesh_parts_by_owner_, data, reuse,
                    [&](u32 id) { return surfaceDraw.GetWorldSurfaceSource(id); },
                    [](const InstanceData& inst) { return content::acquire_rhi_mesh_asset(inst.ResolveRHIMeshId()); },
                    cacheUV ? scene_snapshot_->GetInstanceData().size() : 0);
            };
            const auto start = trace ? Clock::now() : Clock::time_point{};
            geometryReady = build(surface_uv_, cacheUV);
            if (trace) buildMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            if (geometryReady && cacheUV && verify) {
                WorldPrimitiveUV reference;
                verified = build(reference, false) && reference.words == surfaceWords;
                if (!verified) {
                    PRIMAL_LOG_STREAM(Error, "Render") << "[StaticUV] reference mismatch epoch=" << surface_scene_epoch_;
                    geometryReady = false;
                }
            }
            if (geometryReady) {
                surface_geometry_epoch_ = surface_scene_epoch_;
                surface_geometry_table_ = table;
            } else {
                surface_uv_.Invalidate();
                surface_uv_.words.clear();
                surface_geometry_epoch_ = ~u64(0);
            }
        }
        const u64 size = surfaceWords.size() * sizeof(u32);
        if (size > slot.surface_capacity) {
            BufferDesc desc{};
            desc.name = "WorldSurfacePrimitiveUV";
            desc.size = size;
            desc.type = BufferType::Structured;
            desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
            desc.bindFlags = u32(BufferUsageFlags::Storage);
            auto replacement = device_->CreateBuffer(desc);
            if (replacement != handles::INVALID_RESOURCE) {
                if (slot.surface_geometry != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.surface_geometry);
                slot.surface_geometry = replacement;
                slot.surface_capacity = size;
                slot.uv_generation = 0;
                slot.surface_epoch = ~u64(0);
            }
        }
        if (!size || slot.surface_capacity < size) geometryReady = false;
        if (geometryReady && (slot.surface_epoch != surface_scene_epoch_ || slot.surface_table != table)) {
            const auto start = trace ? Clock::now() : Clock::time_point{};
            if (void* dst = device_->MapBuffer(slot.surface_geometry)) {
                const size_t copied = surface_uv_.Upload(dst, slot.uv_generation);
                device_->UnmapBuffer(slot.surface_geometry);
                if (trace) {
                    const double uploadMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                    PRIMAL_LOG_STREAM(Info, "Render") << "[StaticUV] slot=" << index
                        << " epoch=" << surface_scene_epoch_ << " hits=" << surface_uv_.hits
                        << " misses=" << surface_uv_.misses << " reused_bytes=" << surface_uv_.reused_bytes
                        << " rebuilt_bytes=" << (cacheUV ? surface_uv_.rebuilt_bytes :
                            (surfaceWords[3] - 4u - 4u * surfaceWords[1]) * sizeof(u32))
                        << " upload_bytes=" << copied << " emitters=" << surfaceWords[2]
                        << " verified=" << u32(verified) << " build_ms=" << buildMs << " upload_ms=" << uploadMs;
                }
                slot.surface_epoch = surface_scene_epoch_;
                slot.surface_table = table;
            } else geometryReady = false;
        }
        if (geometryReady) {
            frame.surface_table = table;
            frame.surface_table_bytes = surfaceDraw.GetWorldSurfaceBytes();
            frame.surface_geometry = slot.surface_geometry;
            frame.surface_geometry_bytes = size;
        }
    }
    frame.surface_emission=surfaceDraw.GetSurfaceEmission();
    if (frame.surface_emission != handles::INVALID_RESOURCE)
        frame.surface_emission_rg=graph.ImportResource("WorldSurfaceEmission",frame.surface_emission);
    else frame.surface_emission=black_texture_;
    WorldShadowPages pages;
    const bool requirePages = batch_main_view_ && world_shadow_pages_ != 0;
    if (requirePages && !geometryReady && std::any_of(world_light_records_.begin(), world_light_records_.end(),
            [](const auto& light) { return light.identity[2] && light.color_intensity.w > 0; })) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] missing caster geometry for batched shadows";
        return {};
    }
    if (world_shadow_pages_ && geometryReady)
        pages = world_shadow_atlas_.AddPass(graph, nanite::GPUDrivenDrawPipeline::Get(), *scene_snapshot_,
                                            world_light_records_, index, world_shadow_pages_,surface_scene_epoch_,rasterGeometryDigest);
    if (requirePages && pages.failed) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] incomplete local shadow pages for slot " << index;
        return {};
    }
    frame.shadow_atlas_rg = pages.depth_rg;
    frame.shadow_atlas = pages.count
        ? pages.depth
        : (device_->GetPlatform() == RHIPlatform::Metal ? handles::INVALID_RESOURCE : black_texture_);
    frame.shadow_views = pages.count ? pages.views : slot.table;
    frame.shadow_view_bytes = pages.count ? u64(pages.count) * 80 : 16;
    frame.sun_depth.fill(black_texture_);
    frame.sun_info = slot.table;
    frame.sun_info_bytes = 16;
    if (geometryReady && sun_index < world_light_records_.size() && !shadows.vsm_enabled &&
        std::all_of(std::begin(shadows.shadow_depth_rg), std::end(shadows.shadow_depth_rg),
                    [](auto handle){ return handle.IsValid(); })) {
        struct alignas(16) SunInfo { u32 owner[4]; math::m4x4 matrices[4]; };
        static_assert(sizeof(SunInfo) == 272);
        SunInfo sun{{sun_index, world_light_records_[sun_index].identity[0], 4u, 0u}, {}};
        std::copy_n(shadows.shadow_matrix, 4, sun.matrices);
        const char* gridOption = std::getenv("PRIMAL_VK_SUN_INTERVALS");
        bool useBounds = !world_shadow_map_ && gridOption && std::strcmp(gridOption,"1")==0 && !surfaceDraw.HasWorldMaskedMaterials();
        const auto& d=world_light_records_[sun_index].direction_outer;
        const std::array<float,3> direction{-d.x,-d.y,-d.z};
        if (useBounds) {
            if (world_sun_bounds_digest_!=rasterGeometryDigest || world_sun_bounds_direction_!=direction) {
                if(world_sun_cancel_) world_sun_cancel_->store(true,std::memory_order_relaxed);
                world_sun_bounds_.clear();
                world_sun_bounds_digest_=rasterGeometryDigest;
                world_sun_bounds_direction_=direction;
                world_sun_stable_frames_=0;
                world_sun_needs_build_=true;
                ++world_sun_bounds_generation_;
            }
            if (world_sun_pending_.valid() && world_sun_pending_.wait_for(std::chrono::seconds(0))==std::future_status::ready) {
                auto completed=world_sun_pending_.get();
                if(world_sun_cancel_ && !world_sun_cancel_->load(std::memory_order_relaxed) &&
                   world_sun_pending_digest_==rasterGeometryDigest && world_sun_pending_direction_==direction) {
                    world_sun_bounds_=std::move(completed);
                    world_sun_needs_build_=false;
                    ++world_sun_bounds_generation_;
                    PRIMAL_LOG_STREAM(Info,"Render")<<"[WorldSunBounds] digest="<<rasterGeometryDigest
                        <<" bytes="<<world_sun_bounds_.size()*16<<" generation="<<world_sun_bounds_generation_;
                }
            }
            if (++world_sun_stable_frames_>=8 && world_sun_needs_build_ && !world_sun_pending_.valid()) {
                world_sun_needs_build_=false;
                const auto& geometry=surface_cache_pass_->GetCertifiedSceneGeometry();
                const size_t geometryBytes=(geometry.top.size()+geometry.bottom.size())*sizeof(ray_geometry::Node)+
                    geometry.triangles.size()*sizeof(ray_geometry::Triangle)+geometry.instances.size()*sizeof(ray_geometry::Instance);
                if (geometryBytes<=64u*1024u*1024u) {
                    std::vector<math::m4x4> transforms;
                    for(const auto& instance:scene_snapshot_->ActiveInstances()) transforms.push_back(instance.world_matrix);
                    world_sun_pending_digest_=rasterGeometryDigest;
                    world_sun_pending_direction_=direction;
                    world_sun_cancel_=std::make_shared<std::atomic_bool>(false);
                    world_sun_pending_=std::async(std::launch::async,
                        [geometry,transforms=std::move(transforms),direction,cancel=world_sun_cancel_]() {
                            return BuildWorldSunBounds(geometry,transforms,math::v3{direction[0],direction[1],direction[2]},cancel.get());
                        });
                }
            }
        }
        const bool publishSun = CanPublishWorldSun(useBounds, world_sun_bounds_.size());
        if (publishSun) sun.owner[3] = 0x43534d31u;
        const u64 boundBytes = useBounds && publishSun
            ? world_sun_bounds_.size() * sizeof(WorldSunBounds::value_type) : 0;
        const char* receiverOption=std::getenv("PRIMAL_VK_SUN_RECEIVER_CACHE");
        const char* screenOption=std::getenv("PRIMAL_VK_SUN_SCREEN_CACHE");
        const bool cacheRequested=(receiverOption && std::strcmp(receiverOption,"1")==0) ||
                                  (screenOption && std::strcmp(screenOption,"1")==0);
        if (boundBytes && cacheRequested && world_sun_bounds_generation_<0xffffffu)
            sun.owner[2] |= u32(world_sun_bounds_generation_)<<8;
        const u64 bytes=sizeof(sun)+boundBytes;
        const u64 sunAllocBytes = std::max<u64>(bytes, 288);
        if (slot.sun_capacity < sunAllocBytes) {
            BufferDesc desc{};
            desc.name = "WorldSunCascades";
            desc.size = sunAllocBytes;
            desc.type = BufferType::Structured;
            desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
            desc.bindFlags = u32(BufferUsageFlags::Storage);
            const auto buffer=device_->CreateBuffer(desc);
            if (buffer!=handles::INVALID_RESOURCE) {
                if(slot.sun_info!=handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.sun_info);
                slot.sun_info=buffer; slot.sun_capacity=sunAllocBytes; slot.sun_generation=0;
            }
        }
        if (slot.sun_capacity >= bytes && slot.sun_info != handles::INVALID_RESOURCE) {
            // Publish a generation only after its complete payload is in this
            // frame slot. Failed uploads retain the no-owner binding above.
            const bool upload = boundBytes && slot.sun_generation != world_sun_bounds_generation_;
            if ((!upload || device_->UpdateBufferData(slot.sun_info, world_sun_bounds_.data(), boundBytes, sizeof(sun))) &&
                device_->UpdateBufferData(slot.sun_info, &sun, sizeof(sun))) {
                if (upload) slot.sun_generation = world_sun_bounds_generation_;
                frame.sun_info = slot.sun_info;
                frame.sun_info_bytes = bytes;
                if (boundBytes && (sun.owner[2]>>8)!=0u) {
                    frame.sun_cache_generation=world_sun_bounds_generation_;
                    frame.sun_entity=world_light_records_[sun_index].identity[0];
                    frame.sun_bias=world_light_records_[sun_index].cone_bias.y;
                }

                auto& draw = nanite::GPUDrivenDrawPipeline::Get();
                for (u32 c=0; c<4; ++c) {
                    frame.sun_depth_rg[c] = shadows.shadow_depth_rg[c];
                    frame.sun_depth[c] = draw.GetShadowMap(c, index);
                }
            }
        }
    }
    if (requirePages && sun_index < world_light_records_.size() && frame.sun_info != slot.sun_info) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] incomplete sun cascades for slot " << index;
        return {};
    }
    frame.sky_sampler = deferred_module_->GetSampler();
    frame.sky_display_mode = sky_display_mode_;
    frame.display_sky = display_sky_cube_ != handles::INVALID_RESOURCE ? display_sky_cube_ : deferred_module_->GetFallbackCube();
    frame.diffuse_sky = deferred_module_->GetFallbackCube();
    const char* sampleOption = std::getenv("PRIMAL_VK_WORLD_SKY_SAMPLES");
    const long samples = sampleOption ? std::strtol(sampleOption, nullptr, 10) : (product_world_gi_ ? 32 : 0);
    if (diffuse_sky_cube_ != handles::INVALID_RESOURCE && samples > 0) {
        frame.diffuse_sky = diffuse_sky_cube_;
        frame.sky_samples = static_cast<u32>(std::clamp(samples, 1L, 512L));
    }
    if (frame.sky_samples) frame.procedural_sky_scale = {};
    else if (diffuse_sky_cleared_) frame.procedural_sky_scale = scene_ambient_scale_;
    if (screen_probe_pass_) screen_probe_pass_->SetProceduralSkyScale(frame.procedural_sky_scale);
    for (auto& volume : ddgi_volumes_)
        if (volume) volume->SetProceduralSkyScale(frame.procedural_sky_scale);
    const u32 header[4]{kWorldLightRecordVersion | (frame.sky_samples << 16), static_cast<u32>(world_light_records_.size()), geometryReady ? 1u : 0u, pages.count};
    const u32 meshEmitterCount = (geometryReady && surfaceWords.size() > 2) ? surfaceWords[2] : 0u;
    frame.sun_only = (world_light_records_.size() == 1 && world_light_records_[0].identity[1] == 0u &&
                      frame.sky_samples == 0u && meshEmitterCount == 0u);
    // No atlas or projected copy required. With one refitted leaf the shader
    // excludes its bounds on both cache reads and writes. Hash the entire
    // remaining background, not just the last frame's refit notification.
    if (geometryReady && frame.sun_only && world_light_records_.front().identity[2] &&
        !world_shadow_pages_ && deferred_module_->UsesScreenSunCache() && !surfaceDraw.HasWorldMaskedMaterials()) {
        using rhi::card_surface_identity::Hash;
        const auto& sun = world_light_records_.front();
        const auto& geo = surface_cache_pass_->GetCertifiedSceneGeometry();
        const auto leaf = geo.SingleRefittedLeaf();
        const u64 material = surfaceDraw.MaterialRevision();
        u64 key = Hash(&material, sizeof(material));
        if (leaf < 0x1ffffu) {
            const u32 moving = geo.top[leaf].links[2];
            frame.sun_moving_leaf = leaf + 1;
            const u64 layout[]{surface_cache_pass_->GetPackedGeometryLayoutEpoch(), leaf, moving, geo.instances.size()};
            key = Hash(layout, sizeof(layout), key);
            // Root bounds also determine the precise directional ray length.
            key = Hash(&geo.top.front(), sizeof(geo.top.front()), key);
            const auto instances = std::span(geo.instances);
            key = Hash(instances.data(), instances.first(moving).size_bytes(), key);
            const auto suffix = instances.subspan(moving + 1);
            key = Hash(suffix.data(), suffix.size_bytes(), key);
        } else {
            const u64 scene[]{rasterGeometryDigest, surface_scene_epoch_};
            key = Hash(scene, sizeof(scene), key);
        }
        frame.sun_cache_generation = Hash(&sun.direction_outer, sizeof(sun.direction_outer), key);
        frame.sun_entity = sun.identity[0];
        frame.sun_bias = sun.cone_bias.y;
    }
    auto* mapped = static_cast<u8*>(device_->MapBuffer(slot.table));
    if (!mapped) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] upload mapping failed for slot " << index;
        return frame;
    }
    std::memcpy(mapped, header, sizeof(header));
    if (!world_light_records_.empty()) {
        auto* uploaded = reinterpret_cast<WorldLightRecord*>(mapped + sizeof(header));
        std::memcpy(uploaded, world_light_records_.data(), bytes - sizeof(header));
        // TLAS owners are compact ordinals, recreated when the scene changes.
        // Resolve the complete authored entity ID against this frame's instances.
        if (geometryReady) {
            const auto& instances = scene_snapshot_->ActiveInstances();
            for (size_t i = 0; i < world_light_records_.size(); ++i) {
                if (uploaded[i].cone_bias.z == 0.f) continue;
                for (u32 owner = 0; owner < instances.size(); ++owner) {
                    if (instances[owner].entity_id != uploaded[i].identity[0]) continue;
                    // 128 MiB descriptor limit bounds the instance count below 2^24.
                    uploaded[i].cone_bias.w = float(owner + 1u);
                    break;
                }
            }
        }
    }
    device_->UnmapBuffer(slot.table);
    if (!geometryReady) {
        // All four descriptors remain valid even when geometry is unknown.
        frame.geometry.fill(slot.table);
        frame.geometry_bytes.fill(sizeof(header));
    }
    slot.external = pointBuild == nullptr;
    slot.completion = fences.Serial(index);
    frame.table = slot.table;
    frame.table_bytes = bytes;
    if (surface_cache_pass_ && surface_cache_pass_->UsesSunRays()) {
        u32 suns = 0;
        bool tagged = false;
        for (const auto& l : world_light_records_) {
            if (l.identity[1] || !l.identity[2]) continue;
            ++suns;
            tagged |= l.cone_bias.z != 0.f || l.cone_bias.w != 0.f;
        }
        surface_cache_pass_->SetSunRayRevision(geometryReady && suns == 1 && !tagged ? lighting_revision_ : 0);
    }
    UploadWorldLightCandidates(index,frame,pointBuild);
    if (device_->GetPlatform() == RHIPlatform::Metal) {
        if (slot.metal_meta == handles::INVALID_RESOURCE) {
            BufferDesc mdesc{};
            mdesc.name = "WorldLightMetalMeta";
            mdesc.size = sizeof(WorldLightMetalMeta);
            mdesc.type = BufferType::Constant;
            mdesc.usage = mdesc.memoryUsage = GPUMemoryUsage::Dynamic;
            mdesc.bindFlags = u32(BufferUsageFlags::Uniform);
            slot.metal_meta = device_->CreateBuffer(mdesc);
        }
        if (slot.metal_meta != handles::INVALID_RESOURCE) {
            WorldLightMetalMeta meta{};
            if (geometryReady) {
                meta.geom_counts[0] = u32(frame.geometry_bytes[0] / sizeof(ray_geometry::Node));
                meta.geom_counts[1] = u32(frame.geometry_bytes[1] / sizeof(ray_geometry::Node));
                meta.geom_counts[2] = u32(frame.geometry_bytes[2] / sizeof(ray_geometry::Triangle));
                meta.geom_counts[3] = u32(frame.geometry_bytes[3] / sizeof(ray_geometry::Instance));
            }
            meta.surface_words = u32(frame.surface_table_bytes / sizeof(u32));
            meta.surface_geom_words = u32(frame.surface_geometry_bytes / sizeof(u32));
            meta.grid_words = u32(frame.candidate_bytes / sizeof(u32));
            meta.sun_bounds_vec4s = frame.sun_info_bytes > 272 ? u32((frame.sun_info_bytes - 272) / 16) : 0u;
            meta.shadow_pages = u32(frame.shadow_view_bytes / 80);
            meta.analytic_records = u32(world_light_records_.size());
            if (device_->UpdateBufferData(slot.metal_meta, &meta, sizeof(meta), 0))
                frame.metal_meta = slot.metal_meta;
        }
    }
    frame.slot = index;
    return frame;
}

// Owned by a single synchronous Render call. The certified geometry is
// immutable from graph construction through recording. Join on early exits
// too, before another pose can replace the BLAS or instance arrays.
struct StandardRenderPipeline::PointCellBuild {
    jobsystem::JobHandle job;
    std::array<float,4> position{};
    bool overBudget{};
    std::vector<u32> words;
    ~PointCellBuild() { if (job.IsValid()) jobsystem::JobSystem::Wait(job); }
};

bool StandardRenderPipeline::FinishPointCells(PointCellBuild& build) {
    if (!build.job.IsValid()) return true;
    cpu_stall_audit::Scope wait("point.wait_upload");
    jobsystem::JobSystem::Wait(build.job);
    // The already uploaded header has no point table. An unavailable
    // projection leaves the exact BVH fallback in effect for this frame.
    if (build.job.HasFailed()) return true;
    auto& cache = static_light_cells_;
    if (build.words.empty()) {
        // A fixed light that exceeds the projection budget stays on the BVH.
        if (build.overBudget) cache.last_point = build.position;
        return true;
    }
    auto& slot = world_light_slots_[0];
    const u64 offset = cache.header.size()*sizeof(u32) + cache.sun_bytes;
    const u64 bytes = build.words.size()*sizeof(u32);
    const u32 point[2]{u32(offset/sizeof(u32)), 1};
    if (!device_->UpdateBufferData(slot.candidates, build.words.data(), bytes, offset)) return true;
    if (!device_->UpdateBufferData(slot.candidates, point, sizeof(point), 8*sizeof(u32))) {
        // A failed flush may already have changed the mapped header.
        return device_->UpdateBufferData(slot.candidates, cache.header.data(), cache.header.size()*sizeof(u32), 0);
    }
    cache.point = std::move(build.words);
    cache.last_point = build.position;
    slot.point_revision = ++cache.point_revision;
    PRIMAL_LOG_STREAM(Info,"Render") << "[StaticLightCells] point_bytes=" << bytes;
    return true;
}

bool StandardRenderPipeline::UploadStaticLightCells(u32 index, WorldLightBinding& frame, PointCellBuild* pointBuild) {
    using namespace rhi;
    // Render waits for completion before the next frame. Share one projection
    // there, never the storage of a borrowed command that may still be in flight.
    const bool shared = !world_light_slots_[index].external && !world_light_slots_[0].external;
    auto& slot = world_light_slots_[shared ? 0 : index];
    auto& cache = static_light_cells_;
    const auto& geometry = surface_cache_pass_->GetCertifiedSceneGeometry();
    const auto& sun = world_light_records_.front();
    const auto& light = world_light_records_.back();
    const bool point = world_light_records_.size()==2;
    if (sun.identity[1]!=0 || !sun.identity[2] || sun.cone_bias.z!=0 ||
        (point && (light.identity[1]!=1 || !light.identity[2]))) return false;

    // TLAS order may change. Track each static owner by its stable BLAS root.
    const auto& owners = scene_snapshot_->ActiveInstances();
    if (owners.size()!=geometry.instances.size() || owners.empty()) return false;
    std::vector<u32> slots(owners.size(),~0u), roots(owners.size(),~0u);
    const auto poses = geometry.PoseRanges();
    const u32 end = poses.empty() ? u32(geometry.bottom.size()) : poses.front().root;
    auto& head=cache.header;
    head.assign(40,0u);
    head[0]=0x53425735u;
    head[3]=u32(world_light_records_.size());
    head[12]=sun.identity[0];
    for(u32 at=0;at<geometry.top.size();++at) {
        const auto& node=geometry.top[at];
        if(!node.links[3]) continue;
        const u32 physical=node.links[2];
        const auto& instance=geometry.instances[physical];
        const u32 id=instance.instance_id;
        if (id>=slots.size()) return false;
        bool fixed=instance.root<end && !(point && owners[id].entity_id==light.identity[0]);
        for(int r=0;r<3 && fixed;++r)for(int c=0;c<4;++c)
            fixed &= instance.inverse_rows[r][c]==float(r==c);
        if(fixed) {
            slots[id]=physical;
            roots[id]=instance.root;
        } else {
            if (head[4]==8) return false;
            head[13+head[4]++]=at;
        }
    }
    while(!roots.empty() && roots.back()==~0u) roots.pop_back();
    if (roots.empty()) return false;
    slots.resize(roots.size());
    head[1]=u32(head.size());
    const auto& d=sun.direction_outer;
    const std::array<float,3> axis{-d.x,-d.y,-d.z};
    const u64 layout=surface_cache_pass_->GetPackedGeometryLayoutEpoch();
    const bool sameLayout=layout==cache.layout ||
        (surface_cache_pass_->PreviousPackedGeometryLayoutEpoch()==cache.layout &&
         geometry.RetainedMeshes().nodes>=cache.node_end);
    auto run = [](u32 count, const std::function<void(u32)>& task) {
        using jobsystem::JobSystem;
        if (JobSystem::IsRunning() && JobSystem::GetWorkerCount()) {
            auto jobs = JobSystem::ParallelFor(count, task);
            JobSystem::Wait(jobs);
        } else {
            for (u32 i=0; i<count; ++i) task(i);
        }
    };
    // Synchronous draws can reuse the uploaded projection without keeping
    // its full CPU copy. A different buffer or a borrowed command needs it
    // rebuilt before upload, even if the geometry layout has not changed.
    constexpr u64 pointCapacity = 6ull * 128 * 128 * (2 + 30) * sizeof(u32);
    const u64 sunOffset=head.size()*sizeof(u32);
    const bool resident=shared && slot.candidate_revision==(cache.sun_revision | (u64(1)<<62)) &&
        slot.candidate_capacity>=sunOffset+cache.sun_bytes+pointCapacity;
    if (!sameLayout || roots!=cache.roots || axis!=cache.axis ||
        (cache.sun_bytes && cache.sun.empty() && !resident)) {
        cpu_stall_audit::Scope build("sun.static_cells");
        cache.sun=BuildWorldSunCells(geometry,slots,math::v3{axis[0],axis[1],axis[2]},camera_position_,run);
        cache.sun_bytes=cache.sun.size()*sizeof(u32);
        cache.roots=std::move(roots);
        cache.axis=axis;
        cache.node_end=end;
        cache.point.clear();
        cache.last_point={};
        ++cache.sun_revision;
        PRIMAL_LOG_STREAM(Info,"Render") << "[StaticLightCells] sun_bytes=" << cache.sun_bytes
            << " owners=" << slots.size() << " movers=" << head[4] << " layout=" << layout;
    }
    cache.layout=layout;
    if (!cache.sun_bytes) return false;
    const auto& p=light.position_range;
    const std::array<float,4> position{p.x,p.y,p.z,p.w};
    // A new segment end cannot use the previous point's projection. Publish
    // its own table on the first frame and reuse it while the source is fixed.
    const bool overlap = shared && point && position != cache.last_point &&
        jobsystem::JobSystem::IsRunning() && jobsystem::JobSystem::GetWorkerCount() > 1;
    if (!point || overlap) {
        cache.point.clear();
        cache.last_point={};
    } else if (position!=cache.last_point) {
        cpu_stall_audit::Scope build("point.static_cells");
        cache.point=BuildWorldPointCells(geometry,slots,math::v3{p.x,p.y,p.z},p.w,run,
                                         std::move(cache.point));
        cache.last_point=position;
        ++cache.point_revision;
        PRIMAL_LOG_STREAM(Info,"Render") << "[StaticLightCells] point_bytes=" << cache.point.size()*4;
    }
    const u64 pointOffset=sunOffset+cache.sun_bytes;
    if (!cache.point.empty()) {
        head[8]=u32(pointOffset/4);
        head[9]=1;
    }
    const u64 bytes=pointOffset+cache.point.size()*4;
    const u64 required=shared ? pointOffset+pointCapacity : bytes;
    if (slot.candidate_capacity<required) {
        BufferDesc desc{};
        desc.name="StaticLightCells";
        desc.size=required;
        desc.type=BufferType::Structured;
        desc.usage=desc.memoryUsage=GPUMemoryUsage::Dynamic;
        desc.bindFlags=u32(BufferUsageFlags::Storage|BufferUsageFlags::TransferSrc);
        auto replacement=device_->CreateBuffer(desc);
        if (replacement==handles::INVALID_RESOURCE) return false;
        if (slot.candidates!=handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.candidates);
        slot.candidates=replacement;
        slot.candidate_capacity=desc.size;
        slot.candidate_revision=0;
        PRIMAL_LOG_STREAM(Info,"Render") << "[StaticLightCells] storage_bytes=" << desc.size
            << " shared=" << shared;
    }
    // The caller already verified the frame slot fence. Only the short
    // owner map and current dynamic TLAS leaves normally need an upload.
    const u64 revision=cache.sun_revision | (u64(1)<<62);
    const bool upload=slot.candidate_revision!=revision;
    if ((upload && !device_->UpdateBufferData(slot.candidates,cache.sun.data(),cache.sun_bytes,sunOffset)) ||
        (!cache.point.empty() && (upload || slot.point_revision!=cache.point_revision) &&
         !device_->UpdateBufferData(slot.candidates,cache.point.data(),cache.point.size()*4,pointOffset)) ||
        !device_->UpdateBufferData(slot.candidates,head.data(),sunOffset,0)) {
        slot.candidate_revision=0;
        return false;
    }
    slot.candidate_revision=revision;
    slot.point_revision=cache.point_revision;
    if (shared && !cache.sun.empty()) std::vector<u32>().swap(cache.sun);
    frame.candidates=slot.candidates;
    frame.candidate_bytes=overlap ? required : bytes;
    if (overlap) {
        // Record descriptors for the reserved range while the workers build
        // the six faces. Publish the offset only after uploading, before Submit.
        pointBuild->position = position;
        pointBuild->words = std::move(cache.point);
        pointBuild->job = jobsystem::JobSystem::Schedule([pointBuild, &geometry, slots=std::move(slots), run] {
            const auto& a = pointBuild->position;
            pointBuild->words = BuildWorldPointCells(geometry, slots, math::v3{a[0],a[1],a[2]}, a[3], run,
                                                     std::move(pointBuild->words), &pointBuild->overBudget);
        });
    }
    // Only a published SBW5 table proves which casters remain static across
    // a TLAS rebuild. Point light changes do not change a directional ray.
    if (surface_cache_pass_->UsesSunRays() && sun.cone_bias.w == 0.f) {
        using rhi::card_surface_identity::Hash;
        const u64 key = Hash(&sun.cone_bias, sizeof(sun.cone_bias), cache.sun_revision);
        surface_cache_pass_->SetSunRayRevision(key, cache.roots);
    }
    return true;
}


void StandardRenderPipeline::UploadWorldLightCandidates(u32 index, WorldLightBinding& frame, PointCellBuild* pointBuild) {
    auto& slot=world_light_slots_[index];
    frame.candidates=slot.table;
    frame.candidate_bytes=16;
    const char* witness=std::getenv("PRIMAL_SUN_BLOCKER_WITNESS");
    const char* option=std::getenv("PRIMAL_VK_LIGHT_GRID");
    const char* cells=std::getenv("PRIMAL_VK_STATIC_LIGHT_CELLS");
    if (cells && std::strcmp(cells,"1")==0 && (!option || std::strcmp(option,"0")==0) &&
        device_->GetPlatform()==rhi::RHIPlatform::Vulkan && deferred_module_->UsesScreenSunCache() &&
        !world_shadow_pages_ && !world_light_records_.empty() && world_light_records_.size()<=2 &&
        frame.geometry_bytes[2]>=sizeof(ray_geometry::Triangle) && scene_snapshot_ && surface_cache_pass_ &&
        !scene_snapshot_->NeedsFullRebuild() && !nanite::GPUDrivenDrawPipeline::Get().HasWorldMaskedMaterials() &&
        UploadStaticLightCells(index,frame,pointBuild)) return;
    // The hint occupies a different magic. Light iteration therefore remains
    // the original complete ordered scan, and WLG retains priority.
    if (!world_shadow_map_ && witness && std::strcmp(witness,"1")==0 && (!option || std::strcmp(option,"0")==0) && world_light_records_.size()<8 &&
        frame.geometry_bytes[2] >= sizeof(ray_geometry::Triangle) &&
        scene_snapshot_ && !scene_snapshot_->NeedsFullRebuild() && surface_cache_pass_) {
        u32 sun=0;
        while (sun<world_light_records_.size() && !(world_light_records_[sun].identity[1]==0 &&
               world_light_records_[sun].identity[2]!=0)) ++sun;
        if (sun<world_light_records_.size()) {
            const auto& geo=surface_cache_pass_->GetCertifiedSceneGeometry();
            const auto& rec=world_light_records_[sun];
            std::array<float,3> direction{-rec.direction_outer.x,-rec.direction_outer.y,-rec.direction_outer.z};
            // Layout changes invalidate physical slots. Motion can retain hints:
            // only a fresh triangle/instance/material intersection can block.
            u64 layout=surface_cache_pass_->GetPackedGeometryLayoutEpoch();
            auto mix=[&](u32 v){layout=(layout^v)*1099511628211ull;};
            mix(u32(geo.triangles.size())); mix(u32(geo.bottom.size()));
            for(const auto& inst:geo.instances) {mix(inst.root);mix(inst.instance_id);}
            const bool changed=layout!=sun_witness_layout_ || direction!=sun_witness_direction_ ||
                sun_witness_words_.empty() || sun_witness_words_[11]!=sun ||
                sun_witness_words_[12]!=rec.identity[0] || sun_witness_words_[3]!=world_light_records_.size();
            if (changed) {
                cpu_stall_audit::Scope buildWitness("sun.build_witness");
                const auto& instances=scene_snapshot_->ActiveInstances();
                std::vector<math::m4x4> transforms;
                transforms.reserve(instances.size());
                for(const auto& inst:instances) transforms.push_back(inst.world_matrix);
                sun_witness_words_=BuildSunBlockerWitness(geo,transforms,
                    math::v3{direction[0],direction[1],direction[2]},sun,rec.identity[0],u32(world_light_records_.size()));
                sun_witness_layout_=layout; sun_witness_direction_=direction;
                sun_witness_revision_=(++candidate_revision_) | (u64(1)<<63);
            }
            if (!sun_witness_words_.empty()) {
                const u64 bytes=sun_witness_words_.size()*sizeof(u32);
                if (slot.candidate_capacity<bytes) {
                    rhi::BufferDesc desc{}; desc.name="SunBlockerWitness"; desc.size=bytes;
                    desc.type=rhi::BufferType::Structured;
                    desc.usage=desc.memoryUsage=rhi::GPUMemoryUsage::Dynamic;
                    desc.bindFlags=u32(rhi::BufferUsageFlags::Storage|rhi::BufferUsageFlags::TransferSrc);
                    auto replacement=device_->CreateBuffer(desc);
                    if (replacement==rhi::handles::INVALID_RESOURCE) return;
                    if (slot.candidates!=rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.candidates);
                    slot.candidates=replacement;slot.candidate_capacity=bytes;slot.candidate_revision=0;
                }
                if (slot.candidate_revision==sun_witness_revision_ ||
                    device_->UpdateBufferData(slot.candidates,sun_witness_words_.data(),bytes,0)) {
                    slot.candidate_revision=sun_witness_revision_;
                    frame.candidates=slot.candidates;frame.candidate_bytes=bytes;
                }
                return;
            }
        }
    }
    if ((option && std::strcmp(option,"0")==0) || !scene_snapshot_ || scene_snapshot_->NeedsFullRebuild() ||
        world_light_records_.empty() || (!option && world_light_records_.size()<8)) return;
    const char* cap=std::getenv("PRIMAL_VK_LIGHT_CELL_CAPACITY");
    const u32 capacity=u32(std::clamp(cap ? std::atoi(cap) : 32,1,256));
    if (candidate_scene_epoch_!=surface_scene_epoch_ || capacity!=candidate_cell_capacity_ ||
        candidate_lights_.size()!=world_light_records_.size() ||
        std::memcmp(candidate_lights_.data(),world_light_records_.data(),world_light_records_.size()*sizeof(WorldLightRecord))!=0) {
        const auto& instances = scene_snapshot_->ActiveInstances();
        const std::span<const InstanceData> receivers{instances.data(), static_cast<std::size_t>(instances.size())};
        candidate_words_ = BuildWorldLightGrid(receivers, world_light_records_, capacity);
        candidate_lights_=world_light_records_;
        candidate_cell_capacity_=capacity;
        candidate_scene_epoch_=surface_scene_epoch_;
        ++candidate_revision_;
    }
    if (candidate_words_.empty()) return;
    const u64 bytes=candidate_words_.size()*sizeof(u32);
    if (slot.candidate_capacity<bytes) {
        rhi::BufferDesc desc{};
        desc.name="WorldLightCandidates"; desc.size=bytes;
        desc.type=rhi::BufferType::Structured;
        desc.usage=desc.memoryUsage=rhi::GPUMemoryUsage::Dynamic;
        desc.bindFlags=u32(rhi::BufferUsageFlags::Storage|rhi::BufferUsageFlags::TransferSrc);
        auto replacement=device_->CreateBuffer(desc);
        if (replacement==rhi::handles::INVALID_RESOURCE) return;
        if (slot.candidates!=rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.candidates);
        slot.candidates=replacement; slot.candidate_capacity=bytes; slot.candidate_revision=0;
    }
    const u32 audit=lumencompare::enabled && lumencompare::Selected("SurfaceCache.LightCandidates") ?
        (std::getenv("PRIMAL_VK_SUN_VERIFY") ? 2u : 1u) : 0u;
    if (slot.candidate_revision!=candidate_revision_ || slot.candidate_audit!=audit || audit) {
        auto* dst=static_cast<u32*>(device_->MapBuffer(slot.candidates));
        if (!dst) return;
        if (slot.candidate_revision!=candidate_revision_) std::memcpy(dst,candidate_words_.data(),bytes);
        dst[14]=audit;
        if (audit) {
            dst[7] = 0; // unknown shadow queries
            std::fill_n(dst+15,5,0u);
        }
        device_->UnmapBuffer(slot.candidates);
        slot.candidate_revision=candidate_revision_;
        slot.candidate_audit=audit;
    }
    frame.candidates=slot.candidates; frame.candidate_bytes=bytes;
}

static SceneLightingParams ResolveViewportLighting(const RenderScene& scene, SceneLightingParams lighting) {
    for (const auto& light : scene.GetLights()) {
        if (light.type != LightType::Directional || !id::is_valid(light.entityId)) continue;
        lighting.light_direction = light.direction;
        lighting.light_color = {light.color.x * light.intensity, light.color.y * light.intensity,
                                light.color.z * light.intensity, 1.0f};
        break;
    }
    return lighting;
}

static void FillSCLightList(lumen::SurfaceCacheFrameData& fd, const RenderScene* scene) {
    fd.sc_light_count = 0;
    if (!scene) return;
    u32 n = 0;
    const f32 directScale = SCDirectIntensityScale();
    for (const auto& rl : scene->GetLights()) {
        if (rl.type == LightType::Area) continue;
        if (n >= lumen::SurfaceCacheFrameData::kSCMaxLights) break;
        const f32 intensity = std::max(rl.intensity, 0.0f) * directScale;
        fd.sc_lights[n * 3 + 0] = math::v4{rl.position.x, rl.position.y, rl.position.z, rl.range};
        fd.sc_lights[n * 3 + 1] = math::v4{rl.color.x * intensity, rl.color.y * intensity,
                                           rl.color.z * intensity, 0.0f};
        fd.sc_lights[n * 3 + 2] = math::v4{rl.direction.x, rl.direction.y, rl.direction.z,
                                           rl.type == LightType::Directional ? 1.0f : 0.0f};
        ++n;
    }
    fd.sc_light_count = n;
}

// P1（2026-09-17 sun-audit §7）：单一太阳合同。BuildRenderGraph 与
// RenderWithCommandBuffer 两个 RenderGraph 站点必须从同一填充器取方向与
// 颜色——两处曾漂移（RenderWithCommandBuffer 的 SC 备用色错用
// ddgi_light_color，与主路径 light_color 相差 1.5×）。
//   - 屏幕直射 / SC 灯表与备用色：light_color（真实太阳）；
//   - DDGI 解析探针驱动：ddgi_light_color（历史 1.5× 档，审计 §7 P1：
//     移除前必须先追踪它在 SC hit/miss/fallback 各分支的消费）。
static void FillSurfaceCacheSunLight(lumen::SurfaceCacheFrameData& fd,
                                     const RenderPipelineSettings& settings,
                                     const RenderScene* scene, bool explicitWorld,
                                     const WorldLightBinding& worldLights) {
    fd.light_direction = rhi::math::Normalize(settings.lighting.light_direction);
    fd.world_lights = worldLights;
    if (explicitWorld) {
        fd.light_count = 0;
        fd.light_color = {};
        return;
    }
    fd.light_count = 1;
    fd.light_color = {settings.lighting.light_color.x,
                      settings.lighting.light_color.y,
                      settings.lighting.light_color.z};
    FillSCLightList(fd, scene);
}

static void FillDDGISunLight(lumen::DDGICameraData& camData,
                             const RenderPipelineSettings& settings, bool explicitWorld) {
    camData.light_direction = rhi::math::Normalize(settings.lighting.light_direction);
    if (explicitWorld) {
        camData.light_color = {};
        return;
    }
    camData.light_color = {settings.lighting.ddgi_light_color.x,
                           settings.lighting.ddgi_light_color.y,
                           settings.lighting.ddgi_light_color.z};
}

// P0（sun-audit §7）：解析后的有效太阳/相机/pass 尺寸参数一次性打到 stderr
// ——采集脚本捕获 render.log 后并入 capture.json（engine_reported），保证
// metadata 与实际 GPU UBO 数值对应（修复旧采集器环境白名单缺
// PRIMAL_DIRECT_LIGHT/PRIMAL_SC_DIRECT_SCALE 的 provenance 缺口）。
struct SunContractSizes {
    u32 render_w = 0, render_h = 0;
    u32 shadow_map_resolution = 0, shadow_cascades = 0;
    float shadow_extents[4] = {};
    u32 sc_atlas = 0, sc_cards = 0, sc_max_cards = 0;
    u32 ddgi_counts[3] = {};
    float ddgi_spacing = 0.0f;
    bool froxel_enabled = false;
    u32 froxel_grid[3] = {};
};

// The world path uploads a packed table and disables the legacy SC and DDGI
// sun. Report its input before submission, without inventing a primary sun.
static std::string SunInputs(const SceneLightingParams& l, const WorldLightBinding* world,
                             std::span<const WorldLightRecord> lights) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    if (!world) {
        const auto d = rhi::math::Normalize(l.light_direction);
        out << std::fixed << std::setprecision(6)
            << "\"light_direction\":[" << d.x << ',' << d.y << ',' << d.z << "],"
            << "\"to_light\":[" << -d.x << ',' << -d.y << ',' << -d.z << "],"
            << "\"direct_light_color\":[" << l.light_color.x << ',' << l.light_color.y << ',' << l.light_color.z << "],"
            << "\"ddgi_probe_light_color\":[" << l.ddgi_light_color.x << ',' << l.ddgi_light_color.y << ',' << l.ddgi_light_color.z << "],"
            << "\"sc_direct_scale\":" << std::setprecision(3) << SCDirectIntensityScale();
    } else {
        const WorldLightRecord* sun = nullptr;
        u32 directional = 0;
        for (const auto& light : lights) {
            if (light.identity[1] != 0) continue;
            ++directional;
            sun = &light;
        }
        out << "\"world_lights\":{\"table_uploaded\":" << std::boolalpha << (world->table != rhi::handles::INVALID_RESOURCE)
            << ",\"records\":" << lights.size() << ",\"sky_samples\":" << world->sky_samples
            << ",\"directional_count\":" << directional;
        if (directional == 1) {
            const auto& d = sun->direction_outer;
            const auto& c = sun->color_intensity;
            out << std::setprecision(9) << ",\"sun\":{\"entity\":" << sun->identity[0]
                << ",\"direction\":[" << d.x << ',' << d.y << ',' << d.z << ']'
                << ",\"color\":[" << c.x << ',' << c.y << ',' << c.z << ']'
                << ",\"intensity\":" << c.w << ",\"photometric\":" << (sun->identity[3] != 0)
                << ",\"casts_shadow\":" << (sun->identity[2] != 0) << '}';
        }
        out << '}';
    }
    return out.str();
}

// One startup and one steady sample per pipeline, including after a rebuild.
bool StandardRenderPipeline::ShouldLogSunContract() {
    if (frameCount_ > 1 && frameCount_ < 30) return false;
    bool& logged = frameCount_ <= 1 ? logged_sun_startup_ : logged_sun_steady_;
    return !std::exchange(logged, true);
}

static void LogSunContract(const SceneLightingParams& l,
                           const math::m4x4& view, const math::m4x4& proj,
                           const SunContractSizes& s, u32 frame, bool linearHDR,
                           const WorldLightBinding* world, std::span<const WorldLightRecord> lights) {
    // 0 = 显式关档（旧固定 lightSizeUV），如实上报 0 而非夹紧后的下限。
    const f32 diameter = l.sun_angular_diameter_deg > 0.0f
        ? std::min(std::max(l.sun_angular_diameter_deg, 0.05f), 10.0f)
        : 0.0f;
    const auto tone = PostProcess::GetToneProvenance(linearHDR);
    std::fprintf(stderr,
                 "[SunContract] {\"graph_frame\":%u,%s,"
                 "\"sun_angular_diameter_deg\":%.4f,"
                 "\"exposure\":{\"ev\":%.4f,\"base\":%.6f,\"effective\":%.6f,"
                 "\"adapt_enabled\":%s,\"force_aces\":%s,\"force_passthrough\":%s,"
                 "\"contrast\":%.4f,\"saturation\":%.4f,\"vignette\":%.4f,"
                 "\"key\":%.4f,\"bloom_intensity\":%.4f},"
                 "\"camera\":{\"view\":[[%.6f,%.6f,%.6f,%.6f],[%.6f,%.6f,%.6f,%.6f],"
                 "[%.6f,%.6f,%.6f,%.6f],[%.6f,%.6f,%.6f,%.6f]],"
                 "\"projection\":[[%.6f,%.6f,%.6f,%.6f],[%.6f,%.6f,%.6f,%.6f],"
                 "[%.6f,%.6f,%.6f,%.6f],[%.6f,%.6f,%.6f,%.6f]]},"
                 "\"passes\":{\"render\":[%u,%u],"
                 "\"shadow\":{\"map_resolution\":%u,\"cascades\":%u,"
                 "\"extents\":[%.1f,%.1f,%.1f,%.1f]},"
                 "\"sc_atlas\":{\"size\":%u,\"cards\":%u,\"max_cards\":%u},"
                 "\"ddgi\":{\"probe_counts\":[%u,%u,%u],\"probe_spacing\":%.4f},"
                 "\"froxel\":{\"enabled\":%s,\"grid\":[%u,%u,%u]}}}\n",
                 frame, SunInputs(l, world, lights).c_str(), diameter,
                 tone.exposure_ev, tone.base_exposure, tone.exposure,
                 tone.adapt_enabled ? "true" : "false",
                 tone.force_aces ? "true" : "false",
                 tone.force_passthrough ? "true" : "false",
                 tone.contrast, tone.saturation, tone.vignette, tone.key,
                 tone.bloom_intensity,
                 math::elem(view, 0, 0), math::elem(view, 0, 1), math::elem(view, 0, 2), math::elem(view, 0, 3),
                 math::elem(view, 1, 0), math::elem(view, 1, 1), math::elem(view, 1, 2), math::elem(view, 1, 3),
                 math::elem(view, 2, 0), math::elem(view, 2, 1), math::elem(view, 2, 2), math::elem(view, 2, 3),
                 math::elem(view, 3, 0), math::elem(view, 3, 1), math::elem(view, 3, 2), math::elem(view, 3, 3),
                 math::elem(proj, 0, 0), math::elem(proj, 0, 1), math::elem(proj, 0, 2), math::elem(proj, 0, 3),
                 math::elem(proj, 1, 0), math::elem(proj, 1, 1), math::elem(proj, 1, 2), math::elem(proj, 1, 3),
                 math::elem(proj, 2, 0), math::elem(proj, 2, 1), math::elem(proj, 2, 2), math::elem(proj, 2, 3),
                 math::elem(proj, 3, 0), math::elem(proj, 3, 1), math::elem(proj, 3, 2), math::elem(proj, 3, 3),
                 s.render_w, s.render_h,
                 s.shadow_map_resolution, s.shadow_cascades,
                 s.shadow_extents[0], s.shadow_extents[1], s.shadow_extents[2], s.shadow_extents[3],
                 s.sc_atlas, s.sc_cards, s.sc_max_cards,
                 s.ddgi_counts[0], s.ddgi_counts[1], s.ddgi_counts[2], s.ddgi_spacing,
                 s.froxel_enabled ? "true" : "false",
                 s.froxel_grid[0], s.froxel_grid[1], s.froxel_grid[2]);
}

// 采集点收集 pass 尺寸真值（const 访问器，null 安全）。
static SunContractSizes GatherSunContractSizes(const RenderPipelineSettings& settings,
                                               u32 render_w, u32 render_h,
                                               const ShadowMapOutputs* shadowOut,
                                               const lumen::SurfaceCachePass* scPass, u32 frame,
                                               const lumen::LumenDDGIPass* ddgiPass) {
    SunContractSizes s{};
    s.render_w = render_w;
    s.render_h = render_h;
    if (shadowOut) {
        s.shadow_map_resolution = shadowOut->shadow_map_resolution;
        s.shadow_cascades = shadowOut->shadow_cascade_count;
        for (u32 c = 0; c < 4; ++c) s.shadow_extents[c] = shadowOut->shadow_cascade_extents[c];
    }
    if (scPass && scPass->IsInitialized()) {
        const auto view = scPass->GetCacheView(frame);
        s.sc_atlas = view.atlas_size;
        s.sc_cards = view.card_count;
        s.sc_max_cards = view.max_card_count;
    }
    if (ddgiPass && ddgiPass->IsInitialized()) {
        const auto& vol = ddgiPass->GetVolumeData();
        s.ddgi_counts[0] = vol.ProbeCounts[0];
        s.ddgi_counts[1] = vol.ProbeCounts[1];
        s.ddgi_counts[2] = vol.ProbeCounts[2];
        s.ddgi_spacing = vol.ProbeSpacing;
    }
    s.froxel_enabled = settings.quality.enable_froxel_fog;
    s.froxel_grid[0] = settings.froxel.grid_width;
    s.froxel_grid[1] = settings.froxel.grid_height;
    s.froxel_grid[2] = settings.froxel.grid_depth;
    return s;
}

// Bloom is a reference-scene presentation effect while the Vulkan HDR path is
// the only path whose input units are known to match the bright-pass threshold.
// 2026-09-17 用户反馈：bloom 观感过强（合成增益 4.0 的大范围光晕把受光区
// 洗白、掩盖间接光结构），默认关闭——PRIMAL_BLOOM=1 显式开启，0/未设=关。
static bool ShouldEnableBloom(const rhi::RHIDeviceBase& device) {
    if (const char* e = std::getenv("PRIMAL_BLOOM")) {
        if (std::strcmp(e, "0") == 0) return false;
        if (std::strcmp(e, "1") == 0) return true;
    }
    (void)device;
    return false;
}

// P3（sponza-gap-audit §4.9）: bright-pass 参数接线——Bloom.frag 的
// threshold/knee/energy 已改为 UBO，由这里从环境变量构造（默认 = 旧标定
// 常数 4/1/0.2，行为零变化）。合成强度见 ToneMappingPass 的
// PRIMAL_BLOOM_INTENSITY。
static PostProcess::BloomParams MakeBloomParams() {
    PostProcess::BloomParams p{};
    auto envF = [](const char* name, float def) {
        if (const char* e = std::getenv(name)) {
            char* end = nullptr;
            float v = std::strtof(e, &end);
            if (end && *end == '\0' && v >= 0.0f) return v;
        }
        return def;
    };
    p.threshold = envF("PRIMAL_BLOOM_THRESHOLD", p.threshold);
    p.knee      = envF("PRIMAL_BLOOM_KNEE", p.knee);
    p.energy    = envF("PRIMAL_BLOOM_ENERGY", p.energy);
    // 2026-09-16: 渐进宽模糊链旋钮（BloomParams 新字段）。passes=1 回到旧
    // 单次 σ2 行为；sigmaBase 缩放整条 σ={2,3,5,8} 链（默认 2.0=名义值）。
    if (const char* e = std::getenv("PRIMAL_BLOOM_PASSES")) {
        int v = (int)std::strtof(e, nullptr);
        if (v >= 1 && v <= 4) p.blurPasses = v;
    }
    p.blurSigmaBase = envF("PRIMAL_BLOOM_SIGMA", p.blurSigmaBase);
    return p;
}

static rendergraph::RGResourceHandle BloomInput(rendergraph::RenderGraph& graph,
                                               rendergraph::RGResourceHandle hdr, u32 slot,
                                               rhi::ResourceHandle black) {
    if (ShouldEnableBloom(graph.GetDevice()))
        return PostProcess::AddBloomPass(graph, hdr, slot, MakeBloomParams()).bloomOutput;
    // Both ACES and passthrough sample bloom. A layout transition alone leaves
    // the texel undefined, so share the pipeline's explicitly zeroed texture.
    return graph.ImportResource("BloomBlack", black, rhi::ResourceState::ShaderResource);
}

static bool PatchSceneTransforms() {
    static const bool enabled = [] {
        const char* value = std::getenv("PRIMAL_SC_PATCH_TRANSFORMS");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static nanite::SDFVoxelizationInput VoxelizationInput(const nanite::GPUDrivenDrawPipeline& draw,
                                                     const RenderSceneSnapshot* snapshot) {
    if (!snapshot) return {};
    const char* tiles = std::getenv("PRIMAL_SDF_VOXEL_TILES");
    if (tiles && std::strcmp(tiles, "0") == 0) return {};
    const auto& instances = snapshot->ActiveInstances();
    auto indices = draw.GetInstanceMeshletBases();
    if (indices.size() < instances.size()) return {};
    return {instances, draw.GetVoxelizationMeshlets(*snapshot), indices.first(instances.size()),
            snapshot, draw.GetMeshletRevision(), PatchSceneTransforms()};
}

// A12/T0.10: cheap scene identity hash — FNV-1a over each proxy's mesh/entity
// ids and world translation bits. Not cryptographic; enough to reject loading
// (or keep) a static probe cache that was baked for a different scene.
static u32 ComputeSceneHash(const RenderScene& scene) {
    u32 h = 2166136261u;
    auto mix = [&h](u32 v) {
        h ^= v;
        h *= 16777619u;
    };
    auto mixFloat = [&mix](float f) {
        u32 bits; std::memcpy(&bits, &f, sizeof(bits));   // simd elements have no address
        mix(bits);
    };
    const auto& proxies = scene.GetProxies();
    mix((u32)proxies.size());
    for (const auto& p : proxies) {
        mix((u32)p.meshId);
        mix((u32)p.entityId);
        mixFloat(math::elem(p.transform, 3, 0));
        mixFloat(math::elem(p.transform, 3, 1));
        mixFloat(math::elem(p.transform, 3, 2));
    }
    return h ? h : 1u;
}

bool StandardRenderPipeline::PublishPlayerWorld() {
    InvalidateSceneBinding();
    // There is no previous binding if a script switches before frame one.
    if (!current_scene_) return true;
    if (product_world_gi_ && model_lods_.empty()) SyncEntitiesToRenderScene(*current_scene_);
    return OnSceneChanged(*current_scene_, false);
}

bool StandardRenderPipeline::OnSceneChanged(const RenderScene& scene, bool first_bind) {
    if (!first_bind && !scene_reset_pending_ && last_bound_scene_id_ == scene.SceneIdentity()) return true;
    if (!first_bind && !scene_reset_pending_) {
        auto& draw = nanite::GPUDrivenDrawPipeline::Get();
        draw.CancelDagStreaming();
        if (!DrainResourceSubmissions()) return false;
        draw.FinishDagSceneAfterDrain();
        if (streaming_manager_ && track_resource_submissions_ &&
            !streaming_manager_->BeginSceneUnload(frameCount_, 0, 0)) return false;
        scene_reset_pending_ = true;
    }
    if (scene_reset_pending_) {
        InvalidatePlacementField();
        // Two worlds can have the same local revision and camera. Neither
        // the previous depth pyramid nor its distance field belongs here.
        if (hzb_system_) hzb_system_->InvalidateHistory();
        nanite::GlobalSDF::Get().MarkAllCascadesForRevox();
        if (streaming_manager_ && track_resource_submissions_ &&
            !streaming_manager_->SetOnDemandPagePoolEnabled(p1_candidate_effective_.onDemandNanite, frameCount_))
            return false;
        // An asynchronous scene can remain without any meshes for many
        // frames. Publish an empty generation before it can see the old cards.
        if (surface_cache_pass_ && surface_cache_pass_->IsInitialized()) {
            auto& gen = surface_cache_pass_->GetCardGenerator();
            if (gen.GetLookupCount() || !gen.HasValidUpload()) {
                gen.ResetRegistrations();
                if (!gen.TryRebuildCardAllocation()) return false;
            }
            surface_cache_pass_->InvalidateGeometryScene();
        }
    }

    // A12/T0.10: the three GI caches (snapshot / DDGI probes / static probe
    // cache) previously survived scene switches untouched — old probe fields
    // and other-scene caches polluted the new scene's first frames.
    if (scene_snapshot_) {
        scene_snapshot_->MarkFullRebuild();
    }
    gi_content_ready_frame_ = 0xFFFFFFFFu;
    if (sc_ddgi_module_) sc_ddgi_module_->InvalidateAssignment();
    sc_registration_done_ = false;
    sc_registration_deferred_frames_ = 0;
    sc_gate_diag_logged_ = false;

    for (u32 vi=0; vi<ddgi_volume_count_; ++vi)
        if (ddgi_volumes_[vi] && ddgi_volumes_[vi]->IsInitialized() &&
            !ddgi_volumes_[vi]->TryClearProbeField()) return false;
    // [WRC] 场景切换同步清场（A12 同语义：不继承旧场景 GI）。
    for (u32 vi = 0; vi < wrc_volume_count_; ++vi) {
        if (wrc_volumes_[vi] && wrc_volumes_[vi]->IsInitialized() &&
            !wrc_volumes_[vi]->TryClearProbeField()) return false;
    }

    // Static probe cache validation (A12): reject a cache baked for a
    // different scene. hash==0 on either side (legacy cache / empty scene)
    // skips validation.
    if (static_probe_volume_ && static_probe_volume_->IsLoaded()) {
        const u32 cacheHash = static_probe_volume_->SceneHash();
        const u32 sceneHash = ComputeSceneHash(scene);
        if (cacheHash != 0 && sceneHash != 0 && cacheHash != sceneHash) {
            static_probe_volume_->InvalidateLoaded();
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[Lumen] Static probe cache rejected by scene hash (cache="
                << cacheHash << " scene=" << sceneHash
                << ") — DDGI re-seeds from trace." << std::endl;
        }
    }

    ResetScreenSpaceGIHistory();
    // UpdatePerFrame computes the cut flag afresh, even for a same-pose switch.
    prev_matrices_valid_ = false;
    PostProcess::ResetTAAHistory();

    PRIMAL_LOG_STREAM(Info, "Render")
        << "[Lumen] Scene " << (first_bind ? "bound" : "switch")
        << " — snapshot rebuild + GI probe reset queued." << std::endl;
    last_bound_scene_id_ = scene.SceneIdentity();
    scene_reset_pending_ = false;
    return true;
}

bool StandardRenderPipeline::UseCurrentProbeLighting(rendergraph::RGResourceHandle lighting,
                                                     rendergraph::RGResourceHandle direct,
                                                     rendergraph::RGResourceHandle irradiance) const {
    // Current-frame DDGI is published before screen probes. On the first frame
    // the previous slot may still be the cleared field, even with a ready scene.
    return product_world_gi_ && gi_content_ready_frame_ != 0xFFFFFFFFu &&
           lighting.IsValid() && direct.IsValid() && irradiance.IsValid() &&
           ddgi_pass_ && ddgi_pass_->IsInitialized() && !ddgi_pass_->GetParams().deferred_field_reset &&
           ddgi_pass_->UsesEarlyHistory();
}

bool StandardRenderPipeline::TryLatchGIContentReady() {
    if (gi_content_ready_frame_ != 0xFFFFFFFFu) return true;

    const bool sdfReady = (has_offline_sdf_ && offline_sdf_texture_ != rhi::handles::INVALID_RESOURCE)
        || nanite::GlobalSDF::Get().IsVoxelizationReady();
    const bool snapshotStable = !scene_snapshot_ || !scene_snapshot_->NeedsFullRebuild();
    const bool cardsReady = !surface_cache_pass_ || sc_registration_done_;
    if (!sdfReady || !snapshotStable || !cardsReady) return true;
    // A late registration can follow a submitted frame with empty cards.
    // Probe buffers are shared across all slots, not just the current one.
    if (frameCount_ && !DrainResourceSubmissions()) return false;
    const u32 readyFrame = static_cast<u32>(frameCount_);

    // A late async card registration must start from the same temporal state
    // as a warm-cache frame-0 registration. Otherwise already-settled DDGI
    // confidence/open-sky data drives SC/DDGI into a different feedback basin.
    for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
        if (ddgi_volumes_[vi] && ddgi_volumes_[vi]->IsInitialized()) {
            if (!ddgi_volumes_[vi]->TryClearProbeField()) return false;
            ddgi_volumes_[vi]->NotifyLightingChanged(readyFrame);
        }
    }
    for (u32 vi = 0; vi < wrc_volume_count_; ++vi) {
        if (wrc_volumes_[vi] && wrc_volumes_[vi]->IsInitialized() &&
            !wrc_volumes_[vi]->TryClearProbeField()) return false;
    }
    gi_content_ready_frame_ = readyFrame;
    if (surface_cache_pass_ && surface_cache_pass_->IsInitialized())
        surface_cache_pass_->RequestTileValidityReset();
    ResetScreenSpaceGIHistory();

    PRIMAL_LOG_STREAM(Info, "Render")
        << "[Lumen] GI content-ready at frame " << readyFrame
        << " — temporal caches reset; GI-local warmup begins." << std::endl;
    return true;
}

void StandardRenderPipeline::ResetComparisonGIHistory() {
    if (!std::getenv("LUMEN_COMPARE_DIR") || !device_) return;
    device_->WaitIdle();
    gi_content_ready_frame_ = 0xFFFFFFFFu;
    sc_registration_done_ = false;
    sc_registration_deferred_frames_ = 0;
    prev_matrices_valid_ = false;
    PostProcess::ResetTAAHistory();
    settings_dirty_ = true; // ApplyConfigChanges recreates Lumen passes.
    PRIMAL_LOG_STREAM(Info, "Render") << "[LUMEN_COMPARE] GI history reset after raster preparation" << std::endl;
}



using namespace rhi;
using namespace rhi::math;
using namespace rendergraph;

// Observe the actual GPU bindings after a successful graph, while the same
// frame's GBuffer and draw inputs are still live. No readbacks on ordinary frames.
static void CaptureDrawGBuffer(rhi::RHIDeviceBase* device, rhi::RHICommandBuffer* cmd,
                               nanite::GPUDrivenDrawPipeline& draw,
                               const RenderSceneSnapshot* snapshot) {
    if (!lumencompare::enabled || !lumencompare::Selected("GI.GBuffer") ||
        !device || !cmd || !draw.IsInitialized() || !snapshot ||
        draw.GetRenderMode() == nanite::GPURenderMode::VisibilityBufferOnly) return;

    constexpr auto state = rhi::ResourceState::ShaderResource;
    lumencompare::Output(device, cmd, "GI.GBuffer", "albedo", draw.GetGBufferAlbedo(), false, state);
    lumencompare::Output(device, cmd, "GI.GBuffer", "normal", draw.GetGBufferNormal(), false, state);
    lumencompare::Output(device, cmd, "GI.GBuffer", "orm", draw.GetGBufferORM(), false, state);
    lumencompare::Output(device, cmd, "GI.GBuffer", "depth", draw.GetGBufferDepthSampleable(), false, state);
    // There is no emission attachment for legacy materials. Do not substitute
    // the lighting pass's black fallback for a missing producer.
    const auto emission = draw.GetSurfaceEmission();
    if (emission != rhi::handles::INVALID_RESOURCE)
        lumencompare::Output(device, cmd, "GI.GBuffer", "emission", emission, false, state);

    if (!std::getenv("LUMEN_COMPARE_CULL_STAGES")) return;
    const auto visibility = draw.GetResults().visibility_buffer;
    if (lumencompare::Selected("Nanite.Visibility") && visibility != rhi::handles::INVALID_RESOURCE)
        lumencompare::Output(device, cmd, "Nanite.Visibility", "packed", visibility, false, state);
    // These are the buffers bound by Stage 3, not the culling inputs. Their
    // allocations may have spare capacity. Copy only the uploaded valid prefix.
    lumencompare::BufferSlice(device, cmd, "GI.GBuffer", "draw-instances",
        draw.GetGlobalInstanceDataBuffer(), 0, u64(snapshot->GetInstanceCount()) * sizeof(InstanceData));
    const auto table = draw.GetMaterialDataBuffer();
    const u64 rowBytes = u64(draw.GetBoundMaterialCount()) * 12 * sizeof(u32);
    if (rowBytes && table != rhi::handles::INVALID_RESOURCE)
        lumencompare::BufferSlice(device, cmd, "GI.GBuffer", "draw-material-rows", table, 0, rowBytes);
    if (draw.HasWorldSurfaceMaterials()) {
        // SMAT follows the equally sized base table. Skip embedded texels between rows and footer.
        constexpr u64 footerBytes = 4 * sizeof(u32);
        lumencompare::BufferSlice(device, cmd, "GI.GBuffer", "draw-surface-rows",
            table, rowBytes, rowBytes);
        lumencompare::BufferSlice(device, cmd, "GI.GBuffer", "draw-surface-footer",
            table, draw.GetWorldSurfaceBytes() - footerBytes, footerBytes);
    }
}

RenderPipeline* RenderPipeline::s_instance = nullptr;

// Descriptor update helper (same pattern as module .cpp files)
struct DescData {
    u32 binding;
    DescriptorType type;
    ResourceHandle resource;
    u32 count = 1;
};

static void UpdateDesc(RHIDeviceBase* device, DescriptorSetHandle set, const DescData* params, u32 count) {
    std::vector<WriteDescriptorSet> writes(count);
    std::vector<DescriptorImageInfo> imageInfos(count);
    std::vector<DescriptorBufferInfo> bufferInfos(count);

    for (u32 i = 0; i < count; ++i) {
        writes[i].dstSet = set;
        writes[i].dstBinding = params[i].binding;
        writes[i].descriptorCount = params[i].count;
        writes[i].descriptorType = params[i].type;

        if (params[i].type == DescriptorType::UniformBuffer || params[i].type == DescriptorType::StorageBuffer) {
            bufferInfos[i].buffer = params[i].resource;
            bufferInfos[i].offset = 0;
            bufferInfos[i].range = ~0ull;
            writes[i].bufferInfo = &bufferInfos[i];
        } else if (params[i].type == DescriptorType::SampledImage || params[i].type == DescriptorType::StorageImage) {
            imageInfos[i].imageView = params[i].resource;
            imageInfos[i].imageLayout = ResourceState::ShaderResource;
            writes[i].imageInfo = &imageInfos[i];
        } else if (params[i].type == DescriptorType::Sampler) {
            imageInfos[i].sampler = static_cast<SamplerHandle>(params[i].resource);
            writes[i].imageInfo = &imageInfos[i];
        }
    }
    device->UpdateDescriptorSets(count, writes.data());
}

// ============================================================================
// X3/A6: GI 五轴配置（GIFiveAxisConfig）→ 现有运行时机制接线。
// 红线：零描述符/RG 结构变化；axes 默认值组合映射后与既有 enable_* 完全一致。
// ============================================================================

// 轴1（空间缓存组合）→ pass 开关覆写：axes 是轴视图单一真源。必须在模块创建
// 前生效——SetLumenConfig 内、InitializeSubsystems 之前调用（gi_gather/fusion/
// sc_ddgi 模块与 InitializeLumenPasses 均按 enable_* 创建）。晚于此的
// SetQualityOverride / SetPassEnabled / UpdateSettings 属用户显式覆盖，优先于
// 轴默认值且不回写 axes（TestModularPipeline 依赖此覆盖序：SetLumenConfig 后
// SetQualityOverride(true, true) 开 SPGI——若在 InitializeLumenPasses 内覆写会
// 把用户覆盖打回轴值）。
static void ApplyGIAxis1_SpaceCaches(RenderPipelineSettings& s) {
    s.quality.enable_surface_cache = s.lumen.axes.use_surface_cache;
    s.quality.enable_ddgi          = s.lumen.axes.use_ddgi_volume;
    s.quality.enable_screen_probes = s.lumen.axes.use_screen_probes;
}

// 轴5（时域策略）→ 三缓存模块 SetTemporalStrategy（X2 已立枚举存储；EMA =
// 现状默认，各模块内自带 early-return，默认档调用为纯 no-op；EMAVarianceClamp/
// Reprojection 的 kernel 分支随 M6/T6.3 CB 化）。
// 轴2（directional SH2|SH3）/轴3（dfg_path Analytic|PreintegratedLUT）：
// config 字段已在 LumenConfig.axes 落位，kernel 分支点随 M6/T6.3 CB 化
// （TODO）——本任务不做 shader 改动。
// 轴1 在 SetLumenConfig 覆写；轴4（传播拓扑边）在两处 Render 路径的
// SC→DDGI AddPass 与 SPGI SetDDGIFallbackData 按 axes 条件门控。
static void ApplyGIaxes(const lumen::GIFiveAxisConfig& axes,
                        const std::array<std::unique_ptr<lumen::LumenDDGIPass>, 4>& ddgi_volumes,
                        u32 ddgi_volume_count,
                        const std::unique_ptr<lumen::SurfaceCachePass>& surface_cache,
                        const std::unique_ptr<lumen::ScreenProbeGIPass>& screen_probes) {
    for (u32 vi = 0; vi < ddgi_volume_count; ++vi)
        if (ddgi_volumes[vi]) ddgi_volumes[vi]->SetTemporalStrategy(axes.temporal);
    if (surface_cache) surface_cache->SetTemporalStrategy(axes.temporal);
    if (screen_probes) screen_probes->SetTemporalStrategy(axes.temporal);
}

// ============================================================================
// Lifecycle
// ============================================================================

StandardRenderPipeline::StandardRenderPipeline(bool product_world_gi, bool editor_world_lights)
    : product_world_gi_(product_world_gi), editor_world_lights_(editor_world_lights) {}

StandardRenderPipeline::~StandardRenderPipeline() {
    if (!TryShutdown()) {
        // Destructing member owners without a completion witness would recycle
        // in-flight GPU resources. Recoverable hosts must use TryShutdown first.
        PRIMAL_LOG_STREAM(Error, "Render") << "Pipeline destroyed with unconfirmed graphics use";
        std::terminate();
    }
}

bool StandardRenderPipeline::Initialize(RHIDeviceBase* device) {
    if (!device) return false;
    device_ = device;
    s_instance = this;
    renderGraph_ = std::make_unique<RenderGraph>(*device);

    gpuOptimizer_ = std::make_unique<rhi::RHIGPUOptimizer>(*device);
    if (!gpuOptimizer_->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[StandardPipeline] GPU Optimizer init failed (non-critical)" << std::endl;
    }

    // Create utility black texture
    // NOTE: Metal heap textures are NOT zero-initialized (contents undefined —
    // the allocator recycles freed memory). The "black" fallback MUST be
    // explicitly cleared or the SPGI/AO/SSGI fallback slots sample recycled
    // garbage. Same proven upload pattern as the FusionCompositeModule volume
    // identity texture.
    {
        TextureDesc desc{};
        desc.size = {1, 1, 1};
        desc.format = DataFormat::RGBA16_Float;
        desc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
        black_texture_ = device->CreateTexture(desc);

        if (black_texture_ != handles::INVALID_RESOURCE) {
            BufferDesc zDesc{};
            zDesc.size = 256;  // Metal minimum buffer allocation
            zDesc.memoryUsage = GPUMemoryUsage::Staging;
            auto staging = device->CreateBuffer(zDesc);
            if (staging != handles::INVALID_RESOURCE) {
                if (void* mapped = device->MapBuffer(staging)) {
                    memset(mapped, 0, 256);
                    device->UnmapBuffer(staging);
                }
                CommandBufferHandle cmdH = device->CreateCommandBuffer(CommandQueueType::Graphics);
                if (cmdH != handles::INVALID_COMMAND_BUFFER) {
                    RHICommandBuffer* cmd = GetCommandBuffer(cmdH);
                    if (cmd && cmd->Begin()) {
                        BufferTextureCopyRegion cr{};
                        cr.imageSubresource = {0, 0, 1};
                        cr.imageExtent = {1, 1, 1};
                        cmd->CopyBufferToTexture(staging, black_texture_, &cr, 1);
                        // One-time transition UNDEFINED → ShaderResource.
                        // FusionComposite samples black_texture_ as fallback
                        // when SSGI/DDGI/SPGI/AO aren't populated; without
                        // this, validation fires VUID-vkCmdDraw-None-09600.
                        ResourceBarrier b{};
                        b.resource = black_texture_;
                        b.beforeState = ResourceState::UnorderedAccess;
                        b.afterState = ResourceState::ShaderResource;
                        b.subresource = RHI_ALL_SUBRESOURCES;
                        b.queueFamily = 0xFFFFFFFF;
                        cmd->InsertBarrier(&b, 1);
                        cmd->End();
                        QueueSubmitInfo si{};
                        si.cmdBuffer = cmdH;
                        device->Submit(si);
                        cmd->WaitForCompletion();
                    }
                    device->DestroyCommandBuffer(cmdH);
                }
                device->DestroyBuffer(staging);
            }
        }
    }

    return true;
}

void StandardRenderPipeline::Shutdown() { (void)TryShutdown(); }

bool StandardRenderPipeline::TryShutdown() {
    if (!device_) return true;
    auto& draw = nanite::GPUDrivenDrawPipeline::Get();
    draw.CancelDagStreaming();
    if (!DrainResourceSubmissions()) return false;
    draw.FinishDagSceneAfterDrain();
    if (streaming_manager_ && !streaming_manager_->Shutdown()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "Pipeline shutdown deferred while resource use is pending";
        return false;
    }
    if (s_instance == this) s_instance = nullptr;
    for (auto* spare : {&spare_skin_, &spare_nanite_, &spare_lighting_}) {
        if (*spare != handles::INVALID_COMMAND_BUFFER)
            device_->DestroyCommandBuffer(std::exchange(*spare, handles::INVALID_COMMAND_BUFFER));
    }
    skin_command_timing_.Shutdown(*device_);
    main_command_timing_.Shutdown(*device_);
    continuation_timing_.Shutdown(*device_);
    if (deferred_samples_ != handles::INVALID_RESOURCE) {
        device_->WaitIdle();
        device_->DestroyBuffer(deferred_samples_);
        deferred_samples_ = handles::INVALID_RESOURCE;
    }
    if (!mesh_parts_by_owner_.empty()) {
        device_->WaitIdle();
        while (!mesh_parts_by_owner_.empty()) UnregisterMeshEntity(mesh_parts_by_owner_.begin()->first);
    }
    ShutdownSubsystems();
    ShutdownLumenPasses();

    // These passes own file-static descriptors and mapped buffers. Release
    // them on their original device, even on a same-size editor restart.
    renderpass::ShutdownToonPass(*device_);
    PostProcess::ShutdownToneMappingPass(*device_);
    PostProcess::ShutdownTAAPass(*device_);
    PostProcess::ShutdownSSRPass(*device_);
    PostProcess::ShutdownBloomPass();

    if (black_texture_ != handles::INVALID_RESOURCE && device_) {
        device_->DestroyTexture(black_texture_);
        black_texture_ = handles::INVALID_RESOURCE;
    }
    if (gpuOptimizer_) {
        gpuOptimizer_->Shutdown();
        gpuOptimizer_.reset();
    }
    renderGraph_.reset();
    // Ordinary pass rebuilds share one host. A final shutdown ends that
    // registration and releases all command/fence and publisher identities.
    if (borrowed_light_slots_) {
        light_slots_ = {};
        light_recording_ = {};
        borrowed_slot_ = UINT32_MAX;
        borrowed_light_slots_ = false;
    }
    requires_recording_rebuild_ = false;
    recorded_temporal_ = false;
    recorded_nanite_draw_ = nullptr;
    geometry_frame_deferred_ = scene_reset_pending_ = false;
    retry_reason_ = RetryReason::None;
    last_bound_scene_id_ = 0;
    current_scene_ = nullptr;
    device_ = nullptr;
    return true;
}

// ============================================================================
// Config
// ============================================================================

bool StandardRenderPipeline::ReloadShader(ShaderHandle shader, const void* data, u32 size) {
    if (!device_ || !data || size == 0) return false;
    return device_->ReloadShader(shader, data, size);
}

bool StandardRenderPipeline::SetDDGIFirstSurfaceGeometry(const void* nodes, u64 nodeBytes,
                                                        const void* triangles, u64 triangleBytes) {
    const char* requested=std::getenv("DDGI_FIRST_SURFACE");
    const char* zeroRequested=std::getenv("DDGI_FIRST_ZERO_CROSS");
    const bool fullRequest=requested && std::strcmp(requested,"1")==0;
    const bool zeroRequest=zeroRequested && std::strcmp(zeroRequested,"1")==0;
    // The pass validates mutual exclusion and scalar mode before enabling.
    // Stage the same bounded geometry for either independent opt-in variant.
    if (!device_ || device_->GetPlatform()!=RHIPlatform::Vulkan ||
        (!fullRequest && !zeroRequest) || (fullRequest && zeroRequest) ||
        !nodes || !triangles || !nodeBytes || !triangleBytes ||
        nodeBytes%48u || triangleBytes%48u || nodeBytes>48u*(1ull<<20) || triangleBytes>48u*(1ull<<22)) {
        PRIMAL_LOG_STREAM(Error,"Render") << "[DDGI_FIRST_SURFACE] pipeline staging rejected";
        return false;
    }
    // UpdateSettings normally rebuilds passes inside the first Render call.
    // Preserve normal initialization timing; do not install into a retired pass.
    const auto* n=static_cast<const u8*>(nodes);const auto* tr=static_cast<const u8*>(triangles);
    ddgi_first_surface_nodes_.assign(n,n+nodeBytes);
    ddgi_first_surface_triangles_.assign(tr,tr+triangleBytes);
    if (!settings_dirty_) {
        for (u32 vi=0;vi<ddgi_volume_count_;++vi)
            if (!ddgi_volumes_[vi] || !ddgi_volumes_[vi]->SetFirstSurfaceGeometry(n,nodeBytes,tr,triangleBytes)) return false;
    }
    PRIMAL_LOG_STREAM(Info,"Render") << "[DDGI_FIRST_SURFACE] current scene geometry staged for actual DDGI volumes";
    return true;
}

bool StandardRenderPipeline::SetDDGIFirstNativeNormalSources(
    rhi::ResourceHandle positions, rhi::ResourceHandle elements,
    rhi::ResourceHandle instances, rhi::ResourceHandle materials,
    rhi::ResourceHandle normalTexture, rhi::SamplerHandle normalSampler,
    const void* triangleMapping, u64 triangleMappingBytes) {
    const char* firstSurface = std::getenv("DDGI_FIRST_SURFACE");
    const char* nativeNormal = std::getenv("DDGI_FIRST_NATIVE_NORMAL");
    if (!device_ || device_->GetPlatform() != RHIPlatform::Vulkan ||
        !firstSurface || std::strcmp(firstSurface, "1") != 0 ||
        !nativeNormal || std::strcmp(nativeNormal, "1") != 0 ||
        normalTexture == handles::INVALID_RESOURCE ||
        normalSampler == handles::INVALID_SAMPLER || !triangleMapping ||
        triangleMappingBytes == 0 || (triangleMappingBytes % 16u) != 0u) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[DDGI_FIRST_NATIVE_NORMAL] pipeline staging rejected" << std::endl;
        return false;
    }

    const auto* mapping = static_cast<const u8*>(triangleMapping);
    ddgi_first_native_triangle_mapping_.assign(mapping, mapping + triangleMappingBytes);
    ddgi_first_native_positions_ = positions;
    ddgi_first_native_elements_ = elements;
    ddgi_first_native_instances_ = instances;
    ddgi_first_native_materials_ = materials;
    ddgi_first_native_normal_texture_ = normalTexture;
    ddgi_first_native_normal_sampler_ = normalSampler;

    // UpdateSettings rebuilds actual DDGI instances during the next frame.
    // Keep the source identity staged in this pipeline and apply it to every
    // live volume only when no rebuild is pending.
    // GPUDrivenDraw creates the four global geometry buffers on its first
    // scene execution, after this LoadScene hook.  Keep the exact mapping and
    // normal-array identity staged when those borrowed handles are not live
    // yet; the NaniteSceneRender callback below refreshes them immediately
    // after the current scene's Execute().
    if (!settings_dirty_ && positions != handles::INVALID_RESOURCE &&
        elements != handles::INVALID_RESOURCE && instances != handles::INVALID_RESOURCE &&
        materials != handles::INVALID_RESOURCE) {
        for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
            if (!ddgi_volumes_[vi] ||
                !ddgi_volumes_[vi]->SetFirstNativeNormalSources(
                    positions, elements, instances, materials, normalTexture,
                    normalSampler, triangleMapping, triangleMappingBytes)) {
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[DDGI_FIRST_NATIVE_NORMAL] actual volume setup failed vi="
                    << vi << std::endl;
                return false;
            }
        }
    }
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[DDGI_FIRST_NATIVE_NORMAL] source identity staged for actual DDGI volumes"
        << (positions == handles::INVALID_RESOURCE ? " (awaiting GPU geometry)" : "")
        << " mapping_bytes=" << triangleMappingBytes << std::endl;
    return true;
}

bool StandardRenderPipeline::SetDDGIAnalyticFirstRhoSources(
    const void* nodes, u64 nodeBytes, const void* triangles, u64 triangleBytes,
    rhi::ResourceHandle positions, rhi::ResourceHandle elements,
    rhi::ResourceHandle instances, rhi::ResourceHandle materials,
    rhi::ResourceHandle albedoTexture, rhi::SamplerHandle albedoSampler,
    const void* triangleMapping, u64 triangleMappingBytes) {
    const char* apply = std::getenv("DDGI_ANALYTIC_FIRST_RHO");
    const char* position = std::getenv("DDGI_ANALYTIC_FIRST_POSITION");
    const char* prefix = std::getenv("DDGI_ANALYTIC_FIRST_RHO_PREFIX");
    const char* dump = std::getenv("DDGI_DUMP");
    const bool requested =
        (apply && std::strcmp(apply, "1") == 0) ||
        (position && (std::strcmp(position, "1") == 0 ||
                      std::strcmp(position, "0") == 0)) ||
        (prefix && prefix[0] && dump && std::strcmp(dump, "2") == 0);
    if (!device_ || device_->GetPlatform() != rhi::RHIPlatform::Vulkan || !requested ||
        !nodes || !triangles || nodeBytes == 0 || triangleBytes == 0 ||
        nodeBytes % 48u || triangleBytes % 48u ||
        nodeBytes > 48u * (1ull << 20) || triangleBytes > 48u * (1ull << 22) ||
        !triangleMapping || triangleMappingBytes == 0 || triangleMappingBytes % 32u ||
        positions == handles::INVALID_RESOURCE || elements == handles::INVALID_RESOURCE ||
        instances == handles::INVALID_RESOURCE || materials == handles::INVALID_RESOURCE ||
        albedoTexture == handles::INVALID_RESOURCE ||
        albedoSampler == handles::INVALID_SAMPLER) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[DDGI_ANALYTIC_FIRST_RHO] pipeline staging rejected" << std::endl;
        return false;
    }
    const auto* n = static_cast<const u8*>(nodes);
    const auto* tr = static_cast<const u8*>(triangles);
    const auto* mapping = static_cast<const u8*>(triangleMapping);
    ddgi_analytic_first_rho_nodes_.assign(n, n + nodeBytes);
    ddgi_analytic_first_rho_triangles_.assign(tr, tr + triangleBytes);
    ddgi_analytic_first_rho_mapping_.assign(mapping, mapping + triangleMappingBytes);
    ddgi_analytic_first_rho_positions_ = positions;
    ddgi_analytic_first_rho_elements_ = elements;
    ddgi_analytic_first_rho_instances_ = instances;
    ddgi_analytic_first_rho_materials_ = materials;
    ddgi_analytic_first_rho_albedo_ = albedoTexture;
    ddgi_analytic_first_rho_sampler_ = albedoSampler;
    if (!settings_dirty_ && positions != handles::INVALID_RESOURCE &&
        elements != handles::INVALID_RESOURCE && instances != handles::INVALID_RESOURCE &&
        materials != handles::INVALID_RESOURCE) {
        for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
            if (!ddgi_volumes_[vi] ||
                !ddgi_volumes_[vi]->SetAnalyticFirstRhoSources(
                    n, nodeBytes, tr, triangleBytes, positions, elements, instances,
                    materials, albedoTexture, albedoSampler, mapping, triangleMappingBytes)) {
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[DDGI_ANALYTIC_FIRST_RHO] actual volume setup failed vi="
                    << vi << std::endl;
                return false;
            }
        }
    }
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[DDGI_ANALYTIC_FIRST_RHO] source identity staged for actual DDGI volumes"
        << " nodes=" << nodeBytes / 48u << " triangles=" << triangleBytes / 48u
        << " mapping_bytes=" << triangleMappingBytes << std::endl;
    return true;
}

bool StandardRenderPipeline::RefreshDDGIFirstNativeNormalSources() {
    const char* nativeNormal = std::getenv("DDGI_FIRST_NATIVE_NORMAL");
    if (!nativeNormal || std::strcmp(nativeNormal, "1") != 0)
        return true;
    if (ddgi_first_native_triangle_mapping_.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[DDGI_FIRST_NATIVE_NORMAL] live refresh rejected: triangle mapping is empty"
            << std::endl;
        return false;
    }
    if (ddgi_volume_count_ == 0) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[DDGI_FIRST_NATIVE_NORMAL] live refresh rejected: no DDGI volumes"
            << std::endl;
        return false;
    }

    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
    const auto livePositions = gpuDraw.GetGlobalVertexBuffer();
    const auto liveElements = gpuDraw.GetGlobalElementBuffer();
    const auto liveInstances = gpuDraw.GetGlobalInstanceDataBuffer();
    const auto liveMaterials = gpuDraw.GetMaterialDataBuffer();
    const auto liveNormal = gpuDraw.GetNormalTextureArray();
    const auto liveSampler = gpuDraw.GetTextureSampler();
    if (livePositions == handles::INVALID_RESOURCE ||
        liveElements == handles::INVALID_RESOURCE ||
        liveInstances == handles::INVALID_RESOURCE ||
        liveMaterials == handles::INVALID_RESOURCE ||
        liveNormal == handles::INVALID_RESOURCE ||
        liveSampler == handles::INVALID_SAMPLER) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[DDGI_FIRST_NATIVE_NORMAL] live refresh rejected: GPUDrivenDraw sources unavailable"
            << std::endl;
        return false;
    }

    const bool changed =
        ddgi_first_native_positions_ != livePositions ||
        ddgi_first_native_elements_ != liveElements ||
        ddgi_first_native_instances_ != liveInstances ||
        ddgi_first_native_materials_ != liveMaterials ||
        ddgi_first_native_normal_texture_ != liveNormal ||
        ddgi_first_native_normal_sampler_ != liveSampler;
    bool needsRebind = changed;
    for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
        if (!ddgi_volumes_[vi] || !ddgi_volumes_[vi]->IsFirstNativeNormalEnabled()) {
            needsRebind = true;
            break;
        }
    }
    if (!needsRebind)
        return true;

    for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
        if (!ddgi_volumes_[vi] ||
            !ddgi_volumes_[vi]->SetFirstNativeNormalSources(
                livePositions, liveElements, liveInstances, liveMaterials,
                liveNormal, liveSampler,
                ddgi_first_native_triangle_mapping_.data(),
                ddgi_first_native_triangle_mapping_.size())) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[DDGI_FIRST_NATIVE_NORMAL] live source refresh failed vi="
                << vi << std::endl;
            return false;
        }
    }
    ddgi_first_native_positions_ = livePositions;
    ddgi_first_native_elements_ = liveElements;
    ddgi_first_native_instances_ = liveInstances;
    ddgi_first_native_materials_ = liveMaterials;
    ddgi_first_native_normal_texture_ = liveNormal;
    ddgi_first_native_normal_sampler_ = liveSampler;
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[DDGI_FIRST_NATIVE_NORMAL] live sources refreshed after GPUDrivenDraw"
        << " volumes=" << ddgi_volume_count_ << std::endl;
    return true;
}

bool StandardRenderPipeline::RefreshDDGIAnalyticFirstRhoSources() {
    const char* apply = std::getenv("DDGI_ANALYTIC_FIRST_RHO");
    const char* position = std::getenv("DDGI_ANALYTIC_FIRST_POSITION");
    const char* prefix = std::getenv("DDGI_ANALYTIC_FIRST_RHO_PREFIX");
    const char* dump = std::getenv("DDGI_DUMP");
    const bool requested =
        (apply && std::strcmp(apply, "1") == 0) ||
        (position && (std::strcmp(position, "1") == 0 ||
                      std::strcmp(position, "0") == 0)) ||
        (prefix && prefix[0] && dump && std::strcmp(dump, "2") == 0);
    if (!requested) return true;
    if (ddgi_analytic_first_rho_nodes_.empty() ||
        ddgi_analytic_first_rho_triangles_.empty() ||
        ddgi_analytic_first_rho_mapping_.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[DDGI_ANALYTIC_FIRST_RHO] live refresh rejected: candidate geometry/mapping is empty"
            << std::endl;
        return false;
    }
    if (ddgi_volume_count_ == 0) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[DDGI_ANALYTIC_FIRST_RHO] live refresh rejected: no DDGI volumes"
            << std::endl;
        return false;
    }
    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
    const auto livePositions = gpuDraw.GetGlobalVertexBuffer();
    const auto liveElements = gpuDraw.GetGlobalElementBuffer();
    const auto liveInstances = gpuDraw.GetGlobalInstanceDataBuffer();
    const auto liveMaterials = gpuDraw.GetMaterialDataBuffer();
    const auto liveAlbedo = gpuDraw.GetAlbedoTextureArray();
    const auto liveSampler = gpuDraw.GetTextureSampler();
    if (livePositions == handles::INVALID_RESOURCE ||
        liveElements == handles::INVALID_RESOURCE ||
        liveInstances == handles::INVALID_RESOURCE ||
        liveMaterials == handles::INVALID_RESOURCE ||
        liveAlbedo == handles::INVALID_RESOURCE ||
        liveSampler == handles::INVALID_SAMPLER) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[DDGI_ANALYTIC_FIRST_RHO] live refresh rejected: GPUDrivenDraw sources unavailable"
            << std::endl;
        return false;
    }
    const bool changed =
        ddgi_analytic_first_rho_positions_ != livePositions ||
        ddgi_analytic_first_rho_elements_ != liveElements ||
        ddgi_analytic_first_rho_instances_ != liveInstances ||
        ddgi_analytic_first_rho_materials_ != liveMaterials ||
        ddgi_analytic_first_rho_albedo_ != liveAlbedo ||
        ddgi_analytic_first_rho_sampler_ != liveSampler;
    bool needsRebind = changed;
    for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
        if (!ddgi_volumes_[vi] || !ddgi_volumes_[vi]->IsAnalyticFirstRhoEnabled()) {
            needsRebind = true;
            break;
        }
    }
    if (!needsRebind) return true;
    for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
        if (!ddgi_volumes_[vi] ||
            !ddgi_volumes_[vi]->SetAnalyticFirstRhoSources(
                ddgi_analytic_first_rho_nodes_.data(), ddgi_analytic_first_rho_nodes_.size(),
                ddgi_analytic_first_rho_triangles_.data(), ddgi_analytic_first_rho_triangles_.size(),
                livePositions, liveElements, liveInstances, liveMaterials,
                liveAlbedo, liveSampler, ddgi_analytic_first_rho_mapping_.data(),
                ddgi_analytic_first_rho_mapping_.size())) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[DDGI_ANALYTIC_FIRST_RHO] live source refresh failed vi="
                << vi << std::endl;
            return false;
        }
    }
    ddgi_analytic_first_rho_positions_ = livePositions;
    ddgi_analytic_first_rho_elements_ = liveElements;
    ddgi_analytic_first_rho_instances_ = liveInstances;
    ddgi_analytic_first_rho_materials_ = liveMaterials;
    ddgi_analytic_first_rho_albedo_ = liveAlbedo;
    ddgi_analytic_first_rho_sampler_ = liveSampler;
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[DDGI_ANALYTIC_FIRST_RHO] live sources refreshed after GPUDrivenDraw"
        << " volumes=" << ddgi_volume_count_ << std::endl;
    return true;
}

bool StandardRenderPipeline::SetFluidParticles(const std::vector<fluid::FluidParticle>& particles) {
    if (particles.empty())
        return !fluid_render_pass_ || fluid_render_pass_->SetParticles(particles);
    if (!device_ || render_width_ == 0 || render_height_ == 0) return false;
    if (!fluid_render_pass_) fluid_render_pass_ = std::make_unique<fluid::FluidRenderPass>();
    if (!fluid_render_pass_->Matches(device_, render_width_, render_height_)) {
        auto replacement = std::make_unique<fluid::FluidRenderPass>();
        if (!replacement->Initialize(device_, render_width_, render_height_, settings_.fluid) ||
            !replacement->SetParticles(particles))
            return false;
        // A resized set of render targets can still be referenced by earlier
        // frame submissions. Retire it before the replacement destroys it.
        if (fluid_render_pass_->IsInitialized()) device_->WaitIdle();
        replacement->SetPreviewStudio(fluid_preview_studio_);
        fluid_render_pass_.swap(replacement);
        return true;
    }
    return fluid_render_pass_->SetParticles(particles);
}

bool StandardRenderPipeline::PrepareFluidVolumeFrame() {
    // Apply graph changes before staging this frame. Recreating the fluid pass
    // inside RenderWithCommandBuffer would discard the freshly uploaded grid.
    if (settings_dirty_ && device_) {
        device_->WaitIdle();
        ApplyConfigChanges();
        return true;
    }
    return !fluid_render_pass_ || !fluid_render_pass_->Matches(device_, render_width_, render_height_);
}

bool StandardRenderPipeline::SetFluidVolumeGrid(const fluid::FluidVolumeGrid& volume, u32 frame_index) {
    if (!device_ || render_width_ == 0 || render_height_ == 0) return false;
    if (!fluid_render_pass_) fluid_render_pass_ = std::make_unique<fluid::FluidRenderPass>();
    if (!fluid_render_pass_->Matches(device_, render_width_, render_height_)) {
        auto replacement = std::make_unique<fluid::FluidRenderPass>();
        if (!replacement->Initialize(device_, render_width_, render_height_, settings_.fluid) ||
            !replacement->SetVolumeGrid(volume, frame_index))
            return false;
        if (fluid_render_pass_->IsInitialized()) device_->WaitIdle();
        replacement->SetPreviewStudio(fluid_preview_studio_);
        fluid_render_pass_.swap(replacement);
        return true;
    }
    return fluid_render_pass_->SetVolumeGrid(volume, frame_index);
}

bool StandardRenderPipeline::SetFluidPreviewStudio(bool enabled) {
    if (enabled && (!fluid_render_pass_ || !fluid_render_pass_->Matches(device_, render_width_, render_height_))) {
        auto replacement = std::make_unique<fluid::FluidRenderPass>();
        if (!replacement->Initialize(device_, render_width_, render_height_, settings_.fluid)) return false;
        if (fluid_render_pass_ && fluid_render_pass_->IsInitialized()) device_->WaitIdle();
        fluid_render_pass_.swap(replacement);
    }
    fluid_preview_studio_ = enabled;
    if (forward_renderer_) forward_renderer_->SetFluidPreviewStudio(enabled);
    if (fluid_render_pass_) fluid_render_pass_->SetPreviewStudio(enabled);
    return true;
}

void StandardRenderPipeline::ClearFluidVolumeGrid() {
    if (fluid_render_pass_) fluid_render_pass_->ClearVolumeGrid();
}

bool StandardRenderPipeline::BuildMainHZB(rhi::RHICommandBuffer* cmd, u32 slot, u32 build) {
    auto& draw = nanite::GPUDrivenDrawPipeline::Get();
    math::v2 jitter{};
    std::optional<nanite::HZBSystem::OcclusionSource> source;
    if (draw.GetLastRasterJitterNDC(static_cast<u32>(frameCount_), jitter))
        source = nanite::HZBSystem::OcclusionSource{proj_matrix_ * view_matrix_, scene_snapshot_->GetDepthIdentity(), jitter};
    const auto result = hzb_system_->BuildHZB(draw.GetGBufferDepthSampleable(), cmd, slot, source, build);
    if (lumencompare::enabled && lumencompare::Selected("Nanite.HZB", true)) {
        // Both graph and external-command paths finish every HZB mip in SRV.
        for (u32 mip = 0; mip < result.mip_levels; ++mip)
            lumencompare::Output(device_, cmd, "Nanite.HZB", "mip-" + std::to_string(mip),
                                 result.hzb_texture, false, rhi::ResourceState::ShaderResource,
                                 mip, result.mip_levels);
    }
    return hzb_system_->HasValidHistory();
}

void StandardRenderPipeline::SetViewportSize(u32 width, u32 height) {
    static const float s_renderScaleEnv = [] {
        if (const char* e = std::getenv("PRIMAL_RENDER_SCALE")) {
            const float v = static_cast<float>(std::atof(e));
            if (v > 0.1f && v <= 2.0f) return v;
        }
        return 1.0f;
    }();
    const u32 newWidth = static_cast<u32>(width * settings_.quality.render_scale * s_renderScaleEnv);
    const u32 newHeight = static_cast<u32>(height * settings_.quality.render_scale * s_renderScaleEnv);
    if (newWidth != render_width_ || newHeight != render_height_ ||
        width != logical_width_ || height != logical_height_) {
        viewport_size_changed_ = true;
        if (subsystems_initialized_ && product_world_gi_ && world_lights_enabled_) resize_world_view_ = true;
    }
    logical_width_ = width;
    logical_height_ = height;
    render_width_ = newWidth;
    render_height_ = newHeight;
}

static void ApplyGIOverrides(RenderPipelineSettings& settings) {
    auto& config = settings.lumen;
    if (!config.ddgi_fit_to_bounds && lumen::ConfigFlag("PRIMAL_DDGI_SCENE_FIT", false))
        config.ddgi_fit_to_bounds = config.ddgi_fit_bounds_auto = true;
    if (config.ddgi_fit_bounds_auto) {
        if (const char* value = std::getenv("PRIMAL_DDGI_FIT_SPACING")) {
            char* end{};
            const float spacing = std::strtof(value, &end);
            if (end != value && !*end && lumen::DDGIFinite(spacing) && spacing > 0)
                config.ddgi_probe_spacing = std::max(0.5f, spacing);
        }
    }
    if (const char* value = std::getenv("PRIMAL_SPGI_ZERO_HIT_GEOMETRY")) {
        for (u32 mode : {0u, 1u, 2u})
            if (std::to_string(mode) == value) config.screen_probes_near_field_mode = mode;
    }
    if (config.screen_probes_near_field_mode > 2) config.screen_probes_near_field_mode = 0;
    if (const char* value = std::getenv("PRIMAL_SPGI_SPACING")) {
        for (u32 spacing : {8u, 12u, 16u, 24u, 32u})
            if (std::to_string(spacing) == value) config.screen_probes_spacing = spacing;
    }
    if (std::getenv("PRIMAL_SPGI_ENABLE")) {
        config.axes.use_screen_probes = lumen::ConfigFlag("PRIMAL_SPGI_ENABLE", config.axes.use_screen_probes);
        settings.quality.enable_screen_probes = config.axes.use_screen_probes;
        if (config.axes.use_screen_probes) config.axes.fallback_spgi_to_ddgi = true;
    }
}

void StandardRenderPipeline::InvalidatePlacementField() {
    ddgi_fit_has_latched_ = false;
    // The owning texture is retired by ShutdownLumenPasses after the submission drain.
    if (ddgi_placement_field_ || (ddgi_pass_ && settings_.lumen.ddgi_fit_to_bounds))
        settings_dirty_ = true;
}

void StandardRenderPipeline::SetSceneAssetContext(std::string_view dir, std::string_view name) {
    if (scene_asset_dir_ == dir && scene_asset_name_ == name) return;
    scene_asset_dir_ = dir;
    scene_asset_name_ = name;
    InvalidatePlacementField();
}

void StandardRenderPipeline::SetDDGIPlacementSdfOverride(std::string_view path) {
    if (ddgi_placement_override_ == path) return;
    ddgi_placement_override_ = path;
    InvalidatePlacementField();
}

void StandardRenderPipeline::UpdateStaticProbeFit(const RenderScene& scene) {
    auto& config = settings_.lumen;
    if (!config.ddgi_fit_to_bounds || !config.ddgi_fit_bounds_auto || has_offline_sdf_ ||
        !config.volume_overrides.empty() || !scene_snapshot_ || scene_snapshot_->NeedsFullRebuild() ||
        scene_snapshot_->HasPendingGeometry()) return;
    const auto layout = scene_snapshot_->LayoutRevision();
    if (ddgi_fit_has_latched_ && ddgi_fit_scene_generation_ == scene.SceneIdentity() &&
        ddgi_fit_layout_revision_ == layout) return;
    const auto instances = scene_snapshot_->ActiveInstances();
    std::unordered_set<id::id_type> allowed(static_entity_ids_.begin(), static_entity_ids_.end());
    std::vector<lumen::DDGIStaticInstanceBoundsInput> inputs;
    inputs.reserve(instances.size());
    for (size_t i = 0; i < instances.size(); ++i) {
        const auto& inst = instances[i];
        if (scene_snapshot_->IsTransientInstance(i) || (!allowed.empty() && !allowed.contains(inst.entity_id)) ||
            scene_snapshot_->GetSkinPose(inst.entity_id))
            continue;
        const game_entity::entity_id eid{inst.entity_id};
        if (game_entity::entity_exists(eid)) {
            game_entity::entity entity{eid};
            if (entity.Has<component::RigidBody>() && entity.Get<component::RigidBody>().mode() != 0) continue;
        }
        lumen::DDGIStaticInstanceBoundsInput input{inst.world_matrix, {}, inst.bounds_radius};
        if (scene_snapshot_->GetInstanceGeometryBounds(i, input.bounds_center, input.local_extents))
            inputs.push_back(input);
    }
    // The layout latch and bounds tolerance suppress jitter without shifting probes relative to geometry.
    const auto result = lumen::DDGIComputeQuantizedStaticBounds(inputs, 0.0f);
    ddgi_fit_scene_generation_ = scene.SceneIdentity();
    ddgi_fit_layout_revision_ = layout;
    if (!result.valid) return;
    const auto lo = result.quantized_min, hi = result.quantized_max;
    const auto budget = std::min(4096u, gi_profile_.max_probes_per_frame);
    // Even a very large scene can always fit the minimum 4x4x4 grid.
    const float cap = std::max({64.f, config.ddgi_probe_spacing, hi.x-lo.x+2*config.ddgi_fit_margin,
                               hi.y-lo.y+2*config.ddgi_fit_margin, hi.z-lo.z+2*config.ddgi_fit_margin});
    const float spacing = lumen::DDGIAdaptiveSpacingFromBounds(lo, hi, config.ddgi_probe_spacing,
                                                              cap, budget, config.ddgi_fit_margin);
    const auto unchanged = [](math::v3 d) {
        return std::abs(d.x) <= 1e-3f && std::abs(d.y) <= 1e-3f && std::abs(d.z) <= 1e-3f;
    };
    if (ddgi_fit_has_latched_ && unchanged(lo-ddgi_fit_latched_min_) && unchanged(hi-ddgi_fit_latched_max_) &&
        std::abs(spacing-ddgi_fit_latched_spacing_) <= 1e-3f) return;
    config.ddgi_fit_bounds_min = ddgi_fit_latched_min_ = lo;
    config.ddgi_fit_bounds_max = ddgi_fit_latched_max_ = hi;
    ddgi_fit_latched_spacing_ = spacing;
    ddgi_fit_has_latched_ = true;
    if (!ddgi_waiting_for_snapshot_) settings_dirty_ = true;
}

void StandardRenderPipeline::SetLumenConfig(const lumen::LumenConfig& config) {
    settings_.lumen = config;
    const bool worldMips = settings_.quality.enable_world_albedo_mips;
    settings_.quality = PipelineQualityConfig::FromPreset(config.quality);
    settings_.quality.enable_world_albedo_mips = worldMips;

    // X3/A6 轴1: axes 覆写 pass 开关（轴视图单一真源）——必须先于下方
    // InitializeSubsystems 的模块创建。注意 FromPreset 与 LumenConfigFromPreset
    // 两表按档位保持一致（见 RenderPipelineConfig.cpp 一致性契约注释），此处
    // 覆写在默认路径上是恒等操作；仅当调用方手工构造 LumenConfig 的 axes 与
    // quality 档位不一致时以 axes 为准。
    ApplyGIAxis1_SpaceCaches(settings_);
    ApplyGIOverrides(settings_);
    ddgi_fit_has_latched_ = false;

    SetViewportSize(logical_width_, logical_height_);

    PRIMAL_LOG_STREAM(Info, "Render") << "[Pipeline] Render scale=" << settings_.quality.render_scale
              << " logical=" << logical_width_ << "x" << logical_height_
              << " render=" << render_width_ << "x" << render_height_ << std::endl;

    if (device_ && !subsystems_initialized_) {
        InitializeSubsystems();
        subsystems_initialized_ = true;
    }
}

void StandardRenderPipeline::SetQualityOverride(bool enable_screen_probes, bool enable_surface_cache) {
    settings_.quality.enable_screen_probes = enable_screen_probes;
    settings_.quality.enable_surface_cache = enable_surface_cache;
    settings_dirty_ = true;
}

// ============================================================================
// Runtime Pass Configuration
// ============================================================================

void StandardRenderPipeline::SetPassEnabled(RenderPassID pass, bool enabled) {
    bool was_enabled = settings_.quality.IsPassEnabled(pass);
    settings_.quality.SetPassEnabled(pass, enabled);
    if (was_enabled != settings_.quality.IsPassEnabled(pass)) {
        settings_dirty_ = true;
        PRIMAL_LOG_STREAM(Info, "Render") << "[Pipeline] Pass '" << GetRenderPassInfo(pass).name
                  << "' " << (enabled ? "enabled" : "disabled") << std::endl;
    }
}

// Snapshot order is the BVH owner index. Group by geometry once instead of
// walking the complete proxy list for every instance on every frame.
static std::vector<math::u32v4> ScreenProbeOwners(const auto& instances, const auto& proxies,
                                                 u32 frame, bool checkSurfaceCoverage) {
    std::unordered_multimap<u64, size_t> byGeometry;
    byGeometry.reserve(proxies.size());
    for (size_t i = 0; i < proxies.size(); ++i) {
        const auto* mesh = cluster::get(proxies[i].meshId);
        if (mesh && mesh->exists) byGeometry.emplace(mesh->geometry_content_id, i);
    }
    const auto& draw = nanite::GPUDrivenDrawPipeline::Get();
    std::vector<math::u32v4> owners;
    owners.reserve(instances.size());
    for (const auto& inst : instances) {
        bool found = false;
        bool opaque = !checkSurfaceCoverage || draw.HasOpaqueMaterialCoverage(inst.material_id);
        const auto [begin, end] = byGeometry.equal_range(inst.geometry_id);
        for (auto it = begin; it != end; ++it) {
            const auto& proxy = proxies[it->second];
            if (proxy.materialId != inst.material_id ||
                std::memcmp(&proxy.transform, &inst.world_matrix, sizeof(inst.world_matrix)) != 0) continue;
            found = true;
            opaque &= proxy.technique == ShaderTechnique::Opaque && proxy.base_color[3] == 1.0f &&
                      proxy.graphVariant == 0;
        }
        owners.push_back(math::u32v4{inst.material_id, found && opaque ? 1u : 0u, u32(owners.size()), frame});
    }
    return owners;
}

static void PrepareSSGIReprojection(const lumen::LumenSSGIPass& pass,
                                    const nanite::GPUDrivenDrawPipeline& draw,
                                    const nanite::DepthHistoryManager* depthHistory,
                                    lumen::SSGICameraData& camera) {
    if (!pass.UsesRasterProjection()) return;
    camera.raster_jitter = [&draw](u32 frame, math::v2& jitter) {
        return draw.GetLastRasterJitterNDC(frame, jitter);
    };
    if (pass.UsesHistoryDepth() && depthHistory && camera.frame_index && !camera.camera_cut) {
        const auto previous = depthHistory->GetPreviousFrameDepth(camera.frame_index);
        if (previous.is_valid) {
            camera.previous_depth = previous.texture;
            camera.previous_depth_frame = previous.frame_index;
        }
    }
}

// GI visibility 的像素预算是逻辑视口的函数，不是渲染目标的函数。
// render_scale（High/Ultra 预设 = 2.0）是光栅超采样旋钮；让它同时乘以每像素
// GI 射线的数量，会把 74% 的帧时间花在四倍冗余的射线上（实测 2560x1440 下
// EnvTrace 71.9ms、1280x720 下 19.8ms，射线数与像素数同比例）。
// 因此 trace/resolve 的网格按 logical/divisor 出图，消费端
// （FusionComposite.frag:87 以 inUv 采样）与分辨率无关。
// PRIMAL_GI_VIS_DIVISOR：1..8，默认 2。
static u32 EnvironmentVisibilityTargetDivisor() {
    static const u32 divisor = [] {
        if (const char* e = std::getenv("PRIMAL_GI_VIS_DIVISOR")) {
            const long v = std::atol(e);
            if (v >= 1 && v <= 8) return static_cast<u32>(v);
        }
        return 2u;
    }();
    return divisor;
}

// Phase B：env-vis 由 4 射线/像素/帧改为 1 射线 + 4 帧时域累积。
// 历史直接取 3 槽环里的 half_[(slot+2)%3]（上一帧的输出），按上一帧
// unjittered proj*view 重投影并用「重投影源纹素是否解出同一世界点」拒绝
// 失配（遮挡变化/切镜）。PRIMAL_ENV_VIS_TEMPORAL=0 可回退到 4 射线基线。
static bool EnvironmentVisibilityTemporal() {
    static const bool enabled = [] {
        const char* e = std::getenv("PRIMAL_ENV_VIS_TEMPORAL");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    return enabled;
}

static bool EnvironmentVisibilityRequested(rhi::RHIDeviceBase* device) {
    const char* value=std::getenv("PRIMAL_IBL_VISIBILITY");
    return device && EnvironmentVisibilityModule::SupportsPlatform(device->GetPlatform()) &&
        !(value && std::strcmp(value,"0")==0);
}

EnvironmentVisibilityOutputs StandardRenderPipeline::AddEnvironmentVisibility(
    rendergraph::RenderGraph& graph,nanite::GPUDrivenDrawPipeline& gpuDraw,u32 slot,rendergraph::RGResourceHandle depthRG,rendergraph::RGResourceHandle normalRG,rendergraph::RGResourceHandle ormRG) {
    EnvironmentVisibilityOutputs result{};
    if(!EnvironmentVisibilityRequested(device_) || !environment_visibility_module_ ||
       !environment_visibility_module_->IsInitialized() || ibl_prefilter_==rhi::handles::INVALID_RESOURCE) return result;
    const bool d3d12 = device_->GetPlatform() == rhi::RHIPlatform::D3D12;
    // The same slot owns the uploaded geometry, constants and mutable descriptor sets.
    if (d3d12 && !device_->FrameSlotCompletions().CanReuse(slot, 0)) return result;
    EnvironmentVisibilityInputs inputs{};
    const char* visibilityMode=std::getenv("PRIMAL_IBL_VISIBILITY");
    inputs.legacy_unoccluded=visibilityMode && std::strcmp(visibilityMode,"unoccluded")==0;
    inputs.depth=gpuDraw.GetGBufferDepthSampleable();inputs.normal=gpuDraw.GetGBufferNormal();inputs.orm=gpuDraw.GetGBufferORM();
    if(inputs.depth==rhi::handles::INVALID_RESOURCE || inputs.normal==rhi::handles::INVALID_RESOURCE ||
       inputs.orm==rhi::handles::INVALID_RESOURCE) return result;
    inputs.depth_rg=depthRG.IsValid()?depthRG:graph.ImportResource("EnvironmentVisibility_Depth",inputs.depth);
    inputs.normal_rg=normalRG.IsValid()?normalRG:graph.ImportResource("EnvironmentVisibility_Normal",inputs.normal);
    inputs.orm_rg=ormRG.IsValid()?ormRG:graph.ImportResource("EnvironmentVisibility_ORM",inputs.orm);
    // Unified BVH-candidate switch (median|sah12|lbvh|hlbvh, legacy
    // PRIMAL_EXPERIMENT_ENV_SAH=1 maps to sah12). Re-read per graph build so
    // the in-process interleaved harness can flip it mid-run.
    const auto experimental_impl=ray_geometry::SelectExperimentalBvhImpl();
    const bool useExperimentalSAH=!d3d12 && experimental_impl!=ray_geometry::BvhImpl::Median && !inputs.legacy_unoccluded;
    if(useExperimentalSAH) {
        // Force the ordinary fallback cache to re-establish its own scene if
        // the opt-in is removed in a process that changes its environment.
        environment_geometry_digest_=0;
        // The candidate is a separate in-memory scene, never written to the
        // shared PBVH cache or substituted for SC's buffers. It is usable only
        // while the actual SC scene and frame-slot witness still match.
        auto* sc=surface_cache_pass_.get();
        lumen::SurfaceCachePass::GeometryWitnessView view{};
        if(sc) {sc->PrepareGeometryConsumer(slot);view=sc->GetGeometryWitnessView(slot);}
        std::vector<ray_geometry::InstanceInput> instances;
        bool complete=scene_snapshot_ && view.ready && view.source_digest;
        if(scene_snapshot_) {
            const auto& source=scene_snapshot_->ActiveInstances();instances.reserve(source.size());
            complete &= !source.empty();
            for(u32 i=0;i<source.size();++i) {
                auto mesh=prism::content::get_rhi_mesh_blas(source[i].ResolveRHIMeshId());
                complete &= mesh!=nullptr;instances.push_back({mesh,source[i].world_matrix,i});
            }
        }
        const u64 digest=complete?ray_geometry::SceneSourceDigest(instances):0;
        complete &= digest && digest==view.source_digest;
        if(complete && !environment_visibility_module_->HasExperimentalGeometryScene(digest,view.scene_epoch))
            complete=environment_visibility_module_->SetExperimentalGeometryScene(instances,digest,view.scene_epoch,*experimental_impl);
        inputs.geometry_still_current=[this,sc,view,digest,complete,slot] {
            if(!complete || !sc || surface_cache_pass_.get()!=sc || !scene_snapshot_ || !environment_visibility_module_ ||
               !environment_visibility_module_->HasExperimentalGeometryScene(digest,view.scene_epoch))return false;
            const auto current=sc->GetGeometryWitnessView(slot);
            if(!experimental_sah::WitnessStillCurrent(view,current,digest))return false;
            std::vector<ray_geometry::InstanceInput> currentInstances;
            const auto& source=scene_snapshot_->ActiveInstances();currentInstances.reserve(source.size());
            if(source.empty())return false;
            for(u32 i=0;i<source.size();++i) {
                auto mesh=prism::content::get_rhi_mesh_blas(source[i].ResolveRHIMeshId());
                if(!mesh)return false;
                currentInstances.push_back({mesh,source[i].world_matrix,i});
            }
            return ray_geometry::SceneSourceDigest(currentInstances)==digest;
        };
    } else if(surface_cache_pass_) {
        surface_cache_pass_->PrepareGeometryConsumer(slot);
        const auto view = surface_cache_pass_->GetGeometryWitnessView(slot);
        inputs.geometry_ready=view.ready;
        for(u32 i=0;i<4;++i) {
            inputs.geometry[i]=view.ready ? view.buffers[i] : rhi::handles::INVALID_RESOURCE;
            if (view.ready && view.capacity[i] != view.sizes[i]) inputs.geometry_bytes[i]=view.sizes[i];
            inputs.geometry_ready &= inputs.geometry[i]!=rhi::handles::INVALID_RESOURCE;
        }
    }
    if(!useExperimentalSAH && inputs.geometry_ready && surface_cache_pass_ && scene_snapshot_ && !scene_snapshot_->NeedsFullRebuild()){
        const char* enabled=std::getenv("PRIMAL_ENV_SDF_HYBRID");
        if(enabled && std::strcmp(enabled,"1")==0){auto* sc=surface_cache_pass_.get();auto binding=sc->GetHybridBinding(slot);bool same=binding.ready;for(u32 i=0;i<4;++i)same=same && binding.handles[i]==inputs.geometry[i];
            if(same){auto* snapshot=scene_snapshot_.get();inputs.hybrid_binding=binding;inputs.hybrid_field=sc->GetHybridField();const char* staleTest=std::getenv("PRIMAL_ENV_FIELD_TEST_STALE_RECORD");const bool forceStale=staleTest && std::strcmp(staleTest,"1")==0;
                // Test-only: first qualification succeeds, closure recheck
                // fails after graph scheduling, exercising the real A route.
                inputs.hybrid_still_current=[this,sc,snapshot,binding,slot,forceStale,calls=0u]() mutable {if(forceStale && calls++>0){PRIMAL_LOG_STREAM(Info,"Render") << "[ENV_FIELD_TEST] stale_after_prepare=1 slot=" << slot;return false;}return surface_cache_pass_.get()==sc && scene_snapshot_.get()==snapshot && !snapshot->NeedsFullRebuild() && environment_hybrid::SameBinding(binding,sc->GetHybridBinding(slot));};}
        }
    }
    if(!useExperimentalSAH && !inputs.geometry_ready && scene_snapshot_) {
        std::vector<ray_geometry::InstanceInput> instances;
        const auto& source=scene_snapshot_->ActiveInstances();instances.reserve(source.size());
        bool complete=!source.empty();
        for(u32 i=0;i<source.size();++i) {
            auto mesh=prism::content::get_rhi_mesh_blas(source[i].ResolveRHIMeshId());complete &= mesh!=nullptr;
            instances.push_back({mesh,source[i].world_matrix,i});
        }
        const u64 digest=complete?ray_geometry::SceneSourceDigest(instances):0;
        if(digest!=environment_geometry_digest_ || !complete) {
            environment_visibility_module_->SetGeometryScene(complete?std::span<const ray_geometry::InstanceInput>(instances):std::span<const ray_geometry::InstanceInput>{});
            environment_geometry_digest_=digest;
        }
    }
    if((device_->GetPlatform()==RHIPlatform::Metal || d3d12) && surface_cache_pass_) {
        auto* sc=surface_cache_pass_.get();
        const auto view=sc->GetGeometryWitnessView(slot);
        inputs.geometry_ready &= view.ready && view.source_digest!=0;
        for(u32 i=0;i<4;++i)inputs.geometry_ready &= inputs.geometry[i]==view.buffers[i];
        inputs.geometry_still_current=[this,sc,view,slot,d3d12] {
            if(surface_cache_pass_.get()!=sc || !view.ready || !view.source_digest)return false;
            const auto now=sc->GetGeometryWitnessView(slot);
            if(!now.ready || now.slot!=view.slot || now.scene_epoch!=view.scene_epoch ||
                now.slot_epoch!=view.slot_epoch || now.source_digest!=view.source_digest)return false;
            for(u32 i=0;i<4;++i) {
                if(now.buffers[i]!=view.buffers[i] || now.sizes[i]!=view.sizes[i])return false;
                u64 bytes=0;
                if(d3d12 && (!device_->GetBufferByteSize(now.buffers[i],bytes) || bytes!=now.sizes[i]))return false;
            }
            return true;
        };
    }
    // Previous-frame unjittered proj*view for temporal history reprojection.
    // Updated at most once per frame so a second render path in the same frame
    // cannot consume its own matrix as history.
    const math::m4x4 viewProjection=proj_matrix_*view_matrix_;
    const math::m4x4 previousViewProjection =
        (environment_visibility_vp_frame_ != frameCount_) ? environment_visibility_prev_view_projection_
                                                         : viewProjection;
    if(environment_visibility_vp_frame_ != frameCount_) {
        environment_visibility_prev_view_projection_=viewProjection;
        environment_visibility_vp_frame_=frameCount_;
    }
    inputs.prev_view_projection=previousViewProjection;
    // The explicit legacy A/B mode pins the lobe to unoccluded; accumulating
    // that against real history would leak occluded samples into it.
    inputs.temporal_accumulation=EnvironmentVisibilityTemporal() && !inputs.legacy_unoccluded && !camera_cut_this_frame_;
    inputs.inverse_view_projection=rhi::math::Inverse(viewProjection);
    inputs.raster_jitter_provider=[&gpuDraw,frame=static_cast<u32>(frameCount_)](rhi::math::v2& jitter){return gpuDraw.GetLastRasterJitterNDC(frame,jitter);};
    inputs.camera_position=camera_position_;inputs.current_buffer_index=slot;inputs.frame_index=static_cast<u32>(frameCount_);
    return environment_visibility_module_->AddPasses(graph,inputs);
}

void StandardRenderPipeline::ConfigureGatherGeometry(GIGatherInputs& inputs,u32 slot) {
    if (lumen::UseSurfaceTransport(device_->GetPlatform(), settings_.lumen) ||
        (gi_gather_module_ && gi_gather_module_->RequiresGeometryConnections())) {
        auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
        inputs.raster_jitter_provider = [&gpuDraw, frame=inputs.frame_index](math::v2& jitter) {
            return gpuDraw.GetLastRasterJitterNDC(frame, jitter);
        };
    }
    if(!gi_gather_module_ || !gi_gather_module_->RequiresGeometryConnections() || !surface_cache_pass_)return;
    surface_cache_pass_->PrepareGeometryConsumer(slot);
    const char* equalBox=std::getenv("PRIMAL_DDGI_GEOMETRY_EQUAL_BOX");
    if(equalBox && std::strcmp(equalBox,"1")==0)surface_cache_pass_->PrepareEqualBoxConsumer(slot);
    const auto view=surface_cache_pass_->GetGeometryWitnessView(slot);
    inputs.geometry_ready=view.ready;inputs.geometry_epoch=view.scene_epoch;inputs.geometry_source_digest=view.source_digest;
    if(const char* cache=std::getenv("PRIMAL_DDGI_INSTANCE_NORMAL_CACHE");cache && std::strcmp(cache,"1")==0)
        inputs.geometry_normal_owners=surface_cache_pass_->GetInstanceNormalOwners();
    for(u32 i=0;i<4;++i){inputs.geometry[i]=view.buffers[i];inputs.geometry_sizes[i]=view.sizes[i];}
    auto* sc=surface_cache_pass_.get();auto* ddgi=inputs.ddgi_pass;
    inputs.equal_box_buffer=view.equal_box_buffer;inputs.equal_box_size=view.equal_box_size;
    inputs.equal_box_flags_hash=view.equal_box_flags_hash;inputs.equal_box_payload_hash=view.equal_box_payload_hash;inputs.equal_box_serial=view.equal_box_serial;
    inputs.equal_box_still_current=[sc,ddgi,view,slot] {
        const auto now=sc->GetGeometryWitnessView(slot);
        if(!view.equal_box_ready || !now.equal_box_ready || !ddgi || now.slot!=view.slot || now.scene_epoch!=view.scene_epoch || now.slot_epoch!=view.slot_epoch || now.source_digest!=view.source_digest ||
           now.equal_box_buffer!=view.equal_box_buffer || now.equal_box_size!=view.equal_box_size || now.equal_box_flags_hash!=view.equal_box_flags_hash || now.equal_box_payload_hash!=view.equal_box_payload_hash || now.equal_box_serial!=view.equal_box_serial)return false;
        for(u32 i=0;i<4;++i)if(now.buffers[i]!=view.buffers[i] || now.sizes[i]!=view.sizes[i] || ddgi->GetMeasuredGeometrySource(i)!=now.buffers[i])return false;
        return true;
    };
    inputs.geometry_upper=view.upper_buffer; inputs.geometry_upper_size=view.upper_size;
    inputs.geometry_upper_original_hash=view.upper_original_hash;inputs.geometry_upper_candidate_hash=view.upper_candidate_hash;
    inputs.geometry_upper_still_current=[sc,ddgi,view,slot] {
        const auto current=sc->GetGeometryWitnessView(slot);
        if(!view.ready || !view.upper_ready || !current.ready || !current.upper_ready || !ddgi ||
           current.slot!=view.slot || current.scene_epoch!=view.scene_epoch || current.slot_epoch!=view.slot_epoch ||
           current.source_digest!=view.source_digest || current.upper_buffer!=view.upper_buffer ||
           current.upper_size!=view.upper_size || current.upper_original_hash!=view.upper_original_hash ||
           current.upper_candidate_hash!=view.upper_candidate_hash) return false;
        for(u32 i=0;i<4;++i) if(current.buffers[i]!=view.buffers[i] || current.sizes[i]!=view.sizes[i] ||
            ddgi->GetMeasuredGeometrySource(i)!=current.buffers[i]) return false;
        return true;
    };
    inputs.geometry_compact_still_current=[sc,ddgi,view,slot] {
        const auto current=sc->GetGeometryWitnessView(slot);
        if(!view.compact_ready || !current.compact_ready || !ddgi || current.slot!=view.slot ||
           current.scene_epoch!=view.scene_epoch || current.slot_epoch!=view.slot_epoch ||
           current.source_digest!=view.source_digest || current.compact_top_max!=view.compact_top_max ||
           current.compact_bottom_max!=view.compact_bottom_max) return false;
        for(u32 i=0;i<4;++i) if(current.buffers[i]!=view.buffers[i] || current.sizes[i]!=view.sizes[i] ||
            ddgi->GetMeasuredGeometrySource(i)!=current.buffers[i]) return false;
        return true;
    };
    inputs.geometry_still_current=[sc,ddgi,view,slot] {
        const auto current=sc->GetGeometryWitnessView(slot);
        if(!current.ready||current.scene_epoch!=view.scene_epoch||current.source_digest!=view.source_digest||
           !ddgi)return false;
        for(u32 i=0;i<4;++i)if(current.buffers[i]!=view.buffers[i]||current.sizes[i]!=view.sizes[i]||
            ddgi->GetMeasuredGeometrySource(i)!=current.buffers[i])return false;
        return true;
    };
    if ((inputs.frame_index == 10 || inputs.frame_index == 350) && ddgi && std::getenv("PRIMAL_F350_GI_BINDINGS")) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[F350GI] frame=" << inputs.frame_index << " slot=" << view.slot
            << " source_epoch=" << view.scene_epoch << " slot_epoch=" << view.slot_epoch
            << " digest=" << view.source_digest << " published=" << view.ready
            << " gather_source_matches=" << inputs.geometry_still_current()
            << " uses_measured=" << ddgi->UsesMeasuredVisibility()
            << " origins=" << ddgi->GetRelocatedOriginsBuffer()
            << " source_bytes=" << view.sizes[0] << "," << view.sizes[1]
            << "," << view.sizes[2] << "," << view.sizes[3] << std::endl;
    }
}

void StandardRenderPipeline::SetIBLResources(rhi::ResourceHandle irradiance,
                                             rhi::ResourceHandle prefilter,
                                             rhi::ResourceHandle brdfLUT) {
    // T4.6.5 part 37: cache handles — apply to deferred module once it exists.
    // If subsystems are already initialized, forward immediately; otherwise
    // InitializeSubsystems will pick them up when it creates the deferred
    // module (call sequence: SetShaderHandles -> SetIBLResources -> SetLumenConfig
    // triggers InitializeSubsystems).
    if (deferred_module_) {
        deferred_module_->SetIBLResources(irradiance, prefilter, brdfLUT);
    }
    // Stash on members for late-init path.
    ibl_irradiance_ = irradiance;
    ibl_prefilter_ = prefilter;
    ibl_brdf_lut_ = brdfLUT;
}

bool StandardRenderPipeline::IsPassEnabled(RenderPassID pass) const {
    return settings_.quality.IsPassEnabled(pass);
}

bool StandardRenderPipeline::IsPassActive(RenderPassID pass) const {
    if (!settings_.quality.IsPassEnabled(pass)) return false;
    switch (pass) {
        case RenderPassID::Shadow:           return shadow_module_ != nullptr;
        case RenderPassID::DeferredLighting: return deferred_module_ != nullptr;
        case RenderPassID::SSAO:             return ssao_pass_ && ssao_pass_->IsInitialized();
        case RenderPassID::DDGI:             return ddgi_pass_ && ddgi_pass_->IsInitialized();
        case RenderPassID::SurfaceCache:     return surface_cache_pass_ && surface_cache_pass_->IsInitialized();
        case RenderPassID::SCDDGIIntegration:return sc_ddgi_module_ && surface_cache_pass_ && ddgi_pass_;
        case RenderPassID::SSGI:             return ssgi_pass_ && ssgi_pass_->IsInitialized();
        case RenderPassID::SSR:              return settings_.quality.enable_ssr;
        case RenderPassID::ScreenProbes:     return screen_probe_pass_ && screen_probe_pass_->IsInitialized();
        case RenderPassID::GIGather:         return gi_gather_module_ && ddgi_pass_ && ddgi_pass_->IsInitialized();
        case RenderPassID::VolumePass:       return (volume_pass_ && volume_pass_->IsInitialized()) ||
                                                     (froxel_fog_pass_ && froxel_fog_pass_->IsInitialized());
        case RenderPassID::VolumeRenderer:   return volume_renderer_ && volume_renderer_->IsInitialized();
        case RenderPassID::FroxelFog:       return froxel_fog_pass_ && froxel_fog_pass_->IsInitialized();
        case RenderPassID::FluidRender:     return fluid_render_pass_ && fluid_render_pass_->IsInitialized();
        case RenderPassID::FusionComposite:  return fusion_module_ != nullptr;
        case RenderPassID::FinalBlit:        return final_blit_module_ != nullptr;
        default: return false;
    }
}

void StandardRenderPipeline::SetSceneFog(bool enabled, float scatteringAlbedo,
                                         float extinctionScale, float fadeRange) {
    auto& fog = settings_.froxel;
    const bool wasEnabled = settings_.quality.enable_froxel_fog;
    const bool changed = std::fabs(fog.scattering_albedo - scatteringAlbedo) > 1e-4f ||
                         std::fabs(fog.extinction_scale - extinctionScale) > 1e-4f ||
                         std::fabs(fog.density_fade_range - fadeRange) > 1e-3f;
    if (enabled == wasEnabled && !changed) return;

    settings_.quality.enable_froxel_fog = enabled;
    fog.scattering_albedo = scatteringAlbedo;
    fog.extinction_scale = extinctionScale;
    fog.density_fade_range = fadeRange;
    // Keep authored values for a later enable. Editing inactive fog must
    // neither rebuild Lumen nor cancel another pending settings change.
    if (wasEnabled || enabled) settings_dirty_ = true;
}

void StandardRenderPipeline::UpdateSettings(const RenderPipelineSettings& settings) {
    settings_ = settings;
    ApplyGIOverrides(settings_);
    ddgi_fit_has_latched_ = false;
    SetViewportSize(logical_width_, logical_height_);
    if (device_ && !subsystems_initialized_) {
        InitializeSubsystems();
        subsystems_initialized_ = true;
    } else {
        settings_dirty_ = true;
    }
}

void StandardRenderPipeline::RefreshCandidateReceipt() {
    p1_candidate_effective_.onDemandSurfaceCache =
        surface_cache_pass_ && surface_cache_pass_->IsOnDemandAtlasesEnabled();
    p1_candidate_effective_.onDemandNanite =
        streaming_manager_ && streaming_manager_->IsOnDemandPagePoolEnabled();
    p1_switch_receipt_ = rhi::MakeP1SwitchReceipt(p1_candidate_requested_, p1_candidate_effective_);
}

void StandardRenderPipeline::SetP1CandidateConfig(const rhi::P1LifecycleConfig& requested) {
    p1_candidate_requested_ = requested;
    if (track_resource_submissions_) {
        if (surface_cache_pass_)
            surface_cache_pass_->SetOnDemandAtlasesEnabled(requested.onDemandSurfaceCache);
        if (streaming_manager_ && requested.onDemandNanite != streaming_manager_->IsOnDemandPagePoolEnabled() &&
            (!DrainResourceSubmissions() ||
             !streaming_manager_->SetOnDemandPagePoolEnabled(requested.onDemandNanite, frameCount_))) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Page pool policy change failed, preserving previous policy";
        }
    }
    RefreshCandidateReceipt();
}

void StandardRenderPipeline::PublishResourceCompletion() {
    const u64 completed = resource_submissions_.Completed();
    if (surface_cache_pass_) surface_cache_pass_->OnFrameSlotCompleted(completed, frameCount_);
    if (streaming_manager_) streaming_manager_->OnFenceCompleted(completed, frameCount_);
}

void StandardRenderPipeline::PollResourceSubmissions(u32 slot) {
    if (scene_snapshot_) scene_snapshot_->ResolveUpload(false);
    if (shadow_module_) shadow_module_->ResolveRecording(slot, false);
    recorded_temporal_ = false;
    recorded_sky_reset_ = false;
    recorded_nanite_draw_ = nullptr;
    if (renderGraph_) renderGraph_->PollTrackedResources(slot);
    if (culling_pipeline_) culling_pipeline_->CancelIndirectReadback();
    for (u32 i = 0; i < wrc_volume_count_; ++i)
        if (wrc_volumes_[i]) wrc_volumes_[i]->CancelProbeReadbacks();
    p1_debug_slot_ = -2;
    if (recorded_surface_cache_ && surface_cache_pass_) surface_cache_pass_->CancelRecording();
    recorded_surface_cache_ = false;
    if (track_resource_submissions_ && resource_submissions_.Poll(device_->FrameSlotCompletions(), slot))
        PublishResourceCompletion();
}

void StandardRenderPipeline::ResolveScreenSpaceRecording(bool submitted) {
    if (ssao_pass_) ssao_pass_->ResolveRecording(submitted);
    if (ssgi_pass_) ssgi_pass_->ResolveRecording(submitted);
}

void StandardRenderPipeline::InvalidateDiscardedSurfaceState() {
    nanite::GlobalSDF::Get().MarkAllCascadesForRevox();
    const bool recordedHZB = hzb_system_ && hzb_system_->HasValidHistory();
    if (hzb_system_) hzb_system_->InvalidateHistory();
    // The camera, jitter and history indices have advanced but their
    // matching GPU writes will never run, including on Metal. Only a
    // fresh pipeline may use temporal history after this late discard.
    if (recorded_temporal_) {
        requires_recording_rebuild_ = true;
        PRIMAL_LOG_STREAM(Error, "Render") << "Discarded temporal recording requires pipeline recreation";
        return;
    }
    if ((!recorded_surface_cache_ && !recordedHZB) || !device_) return;
    const auto platform = device_->GetPlatform();
    if (platform != RHIPlatform::Vulkan && platform != RHIPlatform::D3D12) return;
    // Both backends advance resource states during encoding. Queue idle
    // proves safety for destruction, but cannot replay missing transitions.
    // A known submission with a failed wait never enters this path.
    requires_recording_rebuild_ = true;
    PRIMAL_LOG_STREAM(Error, "Render") << "Discarded "
        << (platform == RHIPlatform::Vulkan ? "Vulkan" : "D3D12")
        << (recorded_surface_cache_ ? " Surface Cache" : " HZB")
        << " recording requires pipeline recreation" << std::endl;
}

void StandardRenderPipeline::RejectNaniteRecording(u32 slot) {
    // Recording may already have advanced a resource transition, page upload
    // or previous-frame transform. No submission was attempted. Cancel the
    // unsubmitted work and require recreation before reusing this pipeline.
    DiscardCurrentRecording(slot);
    requires_recording_rebuild_ = true;
    PRIMAL_LOG_STREAM(Error, "Render") << "Discarded Nanite recording requires pipeline recreation" << std::endl;
}

void StandardRenderPipeline::DiscardResourceRecording(u32 slot) {
    if (!borrowed_light_slots_) DiscardCurrentRecording(slot);
}

bool StandardRenderPipeline::DiscardResourceRecording(u32 slot, SyncHandle fence,
                                                       CommandBufferHandle command, u64 serial) {
    if (borrowed_light_slots_ &&
        (borrowed_slot_ == UINT32_MAX || !serial || slot != borrowed_slot_ ||
         serial != light_recording_.serial || command != light_recording_.command ||
         fence != light_recording_.fence)) return false;
    return DiscardCurrentRecording(slot);
}

bool StandardRenderPipeline::DiscardCurrentRecording(u32 slot, bool restored) {
    if (borrowed_light_slots_) {
        if (uncertain_submission_ || light_slots_.NeedsDrain() ||
            (borrowed_slot_ != UINT32_MAX && borrowed_slot_ != slot)) return false;
        if (light_slots_.Pending() && !light_slots_.Cancel(slot, light_recording_.serial)) return false;
        borrowed_slot_ = UINT32_MAX;
        light_recording_ = {};
    }
    if (culling_pipeline_) culling_pipeline_->CancelIndirectReadback();
    for (u32 i = 0; i < wrc_volume_count_; ++i)
        if (wrc_volumes_[i]) wrc_volumes_[i]->CancelProbeReadbacks();
    if (renderGraph_) renderGraph_->CancelTrackedResources();
    if (scene_snapshot_) scene_snapshot_->ResolveUpload(false);
    if (shadow_module_) shadow_module_->ResolveRecording(slot, false);
    if (restored) {
        if (ssgi_pass_) ssgi_pass_->CancelUnsubmittedFrame();
        if (ssao_pass_) ssao_pass_->ResolveRecording(false);
    } else {
        ResolveScreenSpaceRecording(false);
    }
    if (geometry_frame_deferred_) return true; // Preserve history from the last submitted frame.
    if (recorded_temporal_ && recorded_nanite_draw_)
        nanite::GPUDrivenDrawPipeline::Get().CompleteStage3Slot(slot, recorded_nanite_draw_);
    if (restored) {
        // Never cull from the discarded camera's HZB receipt. The previous
        // depth and color slots are independent of this occlusion hint.
        if (hzb_system_) hzb_system_->InvalidateHistory();
        recorded_temporal_ = false;
        recorded_nanite_draw_ = nullptr;
        recorded_surface_cache_ = false;
    } else {
        InvalidateDiscardedSurfaceState();
    }
    if (streaming_manager_) streaming_manager_->CancelDraw(slot);
    if (recorded_surface_cache_ && surface_cache_pass_) surface_cache_pass_->CancelRecording();
    recorded_surface_cache_ = false;
    return true;
}

bool StandardRenderPipeline::CommitResourceSubmission(u32 slot, SyncHandle fence, bool submitted) {
    return CommitResourceSubmission(slot, fence, submitted, handles::INVALID_COMMAND_BUFFER, 0);
}

bool StandardRenderPipeline::CommitResourceSubmission(u32 slot, SyncHandle fence, bool submitted,
                                                       CommandBufferHandle command, u64 serial) {
    // A stale callback cannot surrender a different borrowed recording.
    // Keep its ownership until its own receipt or an explicit, known discard.
    if (borrowed_light_slots_ && borrowed_slot_ != UINT32_MAX &&
        (slot != borrowed_slot_ || serial != light_recording_.serial ||
         command != light_recording_.command || fence != light_recording_.fence)) {
        requires_recording_rebuild_ = true;
        PRIMAL_LOG_STREAM(Error, "Render") << "[SurfaceCache] wrong borrowed recording identity";
        return false;
    }
    if (borrowed_light_slots_ &&
        (borrowed_slot_ == UINT32_MAX || !serial ||
         !device_ || device_->FrameSlotCompletions().Serial(slot) != serial ||
         !device_->FrameSlotCompletions().CanReuse(slot, 0))) {
        // A changed receipt cannot prove which command reached the queue.
        if (recorded_surface_cache_ && surface_cache_pass_)
            surface_cache_pass_->InvalidateAtlasCompletionProof();
        light_slots_.RequireDrain();
        if (renderGraph_) renderGraph_->QuarantineTrackedResources();
        uncertain_submission_ = requires_recording_rebuild_ = true;
        uncertain_slot_ = borrowed_slot_ < MAX_FRAMES_IN_FLIGHT ? borrowed_slot_ : 0;
        PRIMAL_LOG_STREAM(Error, "Render") << "[SurfaceCache] unrecognized borrowed submission";
        return false;
    }
    if (culling_pipeline_) culling_pipeline_->CommitIndirectReadback(slot, submitted);
    for (u32 i = 0; i < wrc_volume_count_; ++i)
        if (wrc_volumes_[i]) wrc_volumes_[i]->CommitProbeReadbacks(slot, submitted);
    p0rg::Submitted(renderGraph_.get(), slot, fence, submitted);
    if (!submitted && device_ && (device_->GetPlatform() == RHIPlatform::D3D12 ||
        (renderGraph_ && renderGraph_->HasTrackedResourcesInRecording()))) {
        // A failed submit receipt does not establish completion. In D3D12
        // ExecuteCommandLists can already have run before Signal fails.
        // Keep both the allocation and the tracked output until confirmed idle.
        InvalidateDiscardedSurfaceState();
        if (borrowed_light_slots_) light_slots_.RequireDrain();
        if (renderGraph_) renderGraph_->QuarantineTrackedResources();
        uncertain_submission_ = true;
        uncertain_slot_ = slot;
        if (!DrainResourceSubmissions()) return false;
    } else if (!submitted) {
        DiscardCurrentRecording(slot);
        return false;
    }
    if (!submitted) return false;
    if (renderGraph_ && !renderGraph_->SubmitTrackedResources(slot)) {
        ResolveScreenSpaceRecording(false);
        requires_recording_rebuild_ = uncertain_submission_ = true;
        uncertain_slot_ = slot;
        PRIMAL_LOG_STREAM(Error, "Render") << "Unrecognized tracked render graph submission";
        return false;
    }
    if (scene_snapshot_) scene_snapshot_->ResolveUpload(true);
    if (shadow_module_) shadow_module_->ResolveRecording(slot, true);
    ResolveScreenSpaceRecording(true);
    recorded_temporal_ = false;
    if (!track_resource_submissions_) {
        if (recorded_surface_cache_ && surface_cache_pass_) surface_cache_pass_->OnRecordingSubmitted();
        recorded_surface_cache_ = false;
        return true;
    }
    const auto& completions = device_->FrameSlotCompletions();
    const u64 ticket = borrowed_light_slots_ && light_slots_.Pending()
        ? light_slots_.Commit(resource_submissions_, completions, slot, serial, command, fence)
        : resource_submissions_.Commit(completions, slot);
    if (borrowed_light_slots_) {
        borrowed_slot_ = UINT32_MAX;
        light_recording_ = {};
    }
    if (!ticket || (recorded_surface_cache_ && surface_cache_pass_ &&
                    !surface_cache_pass_->RecordLedgerLastUseSubmit(frameCount_, slot, ticket))) {
        // The command was submitted. A lost owner receipt cannot authorize
        // another recording, resource recycling or a successful shutdown.
        if (recorded_surface_cache_ && surface_cache_pass_)
            surface_cache_pass_->InvalidateAtlasCompletionProof();
        if (hzb_system_) hzb_system_->InvalidateHistory();
        requires_recording_rebuild_ = true;
        uncertain_submission_ = true;
        uncertain_slot_ = slot;
        PRIMAL_LOG_STREAM(Error, "Render") << "Untracked graphics submission requires confirmed idle and recreation";
        return false;
    }
    latest_graphics_fence_ = fence;
    recorded_surface_cache_ = false;
    RefreshCandidateReceipt();
    return !streaming_manager_ || streaming_manager_->OnDrawSubmitted(frameCount_, slot, ticket);
}

bool StandardRenderPipeline::FinishOffscreenSubmission(u32 slot, SyncHandle fence,
                                                        CommandBufferHandle handle, bool submitted) {
    return FinishOffscreenSubmissionWithWait(slot, fence, handle, submitted,
        [](RHICommandBuffer& cmd) {
            cpu_stall_audit::Scope phase("render.wait_completion");
            return cmd.WaitForCompletion();
        });
}

bool StandardRenderPipeline::ResolveOffscreenSubmission(u32 slot, CommandBufferHandle handle,
                                                         bool submitted, bool completed) {
    if (shadow_module_) shadow_module_->CompleteAfterWait(slot, submitted && completed);
    if (completed) {
        if (submitted) nanite::GPUDrivenDrawPipeline::Get().CompleteDagUploadsAfterWait();
        if (submitted && !track_resource_submissions_ && !borrowed_light_slots_ && !editor_mode_ &&
            surface_cache_pass_ && device_->GetPlatform() == RHIPlatform::Vulkan)
            surface_cache_pass_->CompleteGeometryRead(slot);
        if (recorded_nanite_draw_) {
            const auto producer = nanite_prefix_ != handles::INVALID_COMMAND_BUFFER ? nanite_prefix_ : handle;
            nanite::GPUDrivenDrawPipeline::Get().CompleteStage3Slot(slot, rhi::GetCommandBuffer(producer));
        }
        if (renderGraph_) renderGraph_->CompleteTrackedResourcesAfterWait(true);
        ResolveScreenSpaceRecording(true);
        if (culling_pipeline_) culling_pipeline_->CompleteIndirectReadbackAfterWait(slot);
        for (u32 i = 0; i < wrc_volume_count_; ++i)
            if (wrc_volumes_[i]) wrc_volumes_[i]->CompleteProbeReadbacksAfterWait(slot);
        // Both backends wait on this command and check the native completion
        // result. No second fence wait is needed to retire that submission.
        if (track_resource_submissions_ &&
            (device_->GetPlatform() == RHIPlatform::Vulkan || device_->GetPlatform() == RHIPlatform::Metal) &&
            resource_submissions_.CompleteLatest(resource_submissions_.Submitted(), true))
            PublishResourceCompletion();
        return true;
    }

    // A failed queue Signal can follow ExecuteCommandLists. A failed wait
    // says nothing about completion. Keep this handle off the free list and
    // block both graph entries until the device confirms all prior work.
    nanite::GlobalSDF::Get().MarkAllCascadesForRevox();
    if (submitted || uncertain_submission_) {
        // Idle makes replacement safe but cannot confirm that the copy ran.
        if (recorded_sky_reset_) {
            sky_reset_pending_ = true;
            gi_history_dirty_ = true;
            if (screen_probe_pass_) screen_probe_pass_->InvalidateCascadeRadiance();
        }
        if (scene_snapshot_) scene_snapshot_->MarkFullRebuild();
        if (renderGraph_) renderGraph_->QuarantineTrackedResources();
        retained_command_ = handle;
        uncertain_submission_ = true;
        uncertain_slot_ = slot;
        if (submitted) (void)DrainResourceSubmissions();
    } else {
        if (renderGraph_) renderGraph_->CancelTrackedResources();
        device_->DestroyCommandBuffer(handle);
        lumencompare::DiscardPending(device_);
    }
    ResolveScreenSpaceRecording(false);
    PRIMAL_LOG_STREAM(Error, "Render") << "Offscreen graphics submission or wait failed";
    return false;
}

void StandardRenderPipeline::RetireNanitePrefix() {
    if (nanite_prefix_ == handles::INVALID_COMMAND_BUFFER) return;
    device_->DestroyCommandBuffer(nanite_prefix_);
    nanite_prefix_ = handles::INVALID_COMMAND_BUFFER;
}

// The first submission may still be writing GBuffer, timestamps and readbacks.
// On failure, do not discard any of them until the queue is known to be idle.
void StandardRenderPipeline::AbortAfterNaniteSubmit(u32 slot) {
    requires_recording_rebuild_ = true;
    uncertain_submission_ = true;
    uncertain_slot_ = slot;
    if (scene_snapshot_) scene_snapshot_->MarkFullRebuild();
    if (renderGraph_) renderGraph_->QuarantineTrackedResources();
    nanite::GlobalSDF::Get().MarkAllCascadesForRevox();
    if (DrainResourceSubmissions()) DiscardCurrentRecording(slot);
    PRIMAL_LOG_STREAM(Error, "Render") << "Incomplete graph after Nanite submission requires pipeline recreation";
}

bool StandardRenderPipeline::DrainResourceSubmissions() {
    // Queue idle does not cancel an unsubmitted recording still owned by the host.
    if (borrowed_light_slots_ && !uncertain_submission_ &&
        (borrowed_slot_ != UINT32_MAX || light_slots_.Pending())) return false;
    if (uncertain_submission_) {
        if (!device_ || !device_->WaitIdleConfirmed()) return false;
        if (recorded_nanite_draw_)
            nanite::GPUDrivenDrawPipeline::Get().CompleteStage3Slot(uncertain_slot_, recorded_nanite_draw_);
        if (renderGraph_) renderGraph_->CompleteTrackedResourcesAfterWait(false);
        ResolveScreenSpaceRecording(false);
        for (u32 i = 0; i < wrc_volume_count_; ++i)
            if (wrc_volumes_[i]) wrc_volumes_[i]->OnProbeReadbacksIdle();
        if (borrowed_light_slots_) {
            if (light_slots_.NeedsDrain() &&
                !light_slots_.OnConfirmedIdle(device_->FrameSlotCompletions())) return false;
            borrowed_slot_ = UINT32_MAX;
            light_recording_ = {};
        }
        if (surface_cache_pass_) surface_cache_pass_->OnConfirmedDeviceIdle();
        RetireNanitePrefix();
        if (retained_command_ != handles::INVALID_COMMAND_BUFFER) {
            device_->DestroyCommandBuffer(retained_command_);
            retained_command_ = handles::INVALID_COMMAND_BUFFER;
        }
        // This also covers host-owned commands. Idle permits release of the
        // discarded recording's copies, never publication as a later frame.
        lumencompare::DiscardPending(device_);
        if (streaming_manager_) streaming_manager_->CancelDraw(uncertain_slot_);
        if (recorded_surface_cache_ && surface_cache_pass_) surface_cache_pass_->CancelRecording();
        uncertain_submission_ = recorded_surface_cache_ = false;
        if (resource_submissions_.CompleteLatest(resource_submissions_.Submitted(), true))
            PublishResourceCompletion();
        return true;
    }
    if (!track_resource_submissions_ && frameCount_ != 0 &&
        device_ && (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                    device_->GetPlatform() == rhi::RHIPlatform::Metal ||
                    device_->GetPlatform() == rhi::RHIPlatform::D3D12)) {
        if (!device_->WaitIdleConfirmed()) return false;
        if (renderGraph_) renderGraph_->CompleteTrackedResourcesAfterWait(false);
        return true;
    }
    if (!resource_submissions_.Pending()) return true;
    if (!device_ || latest_graphics_fence_ == handles::INVALID_SYNC) return false;
    const u64 ticket = resource_submissions_.Submitted();
    if (!resource_submissions_.CompleteLatest(ticket, device_->WaitForSync(latest_graphics_fence_, 30000)))
        return false;
    PublishResourceCompletion();
    if (renderGraph_) renderGraph_->CompleteTrackedResourcesAfterWait(false);
    return true;
}

bool StandardRenderPipeline::ApplyConfigChanges() {
    if (!settings_dirty_) return false;
    // A quality rebuild tears down the dependent DDGI/WRC passes as well.
    // Keep the complete previous generation on a timeout and retry next frame.
    if (!DrainResourceSubmissions()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "Lumen rebuild deferred while graphics work is pending";
        return false;
    }
    settings_dirty_ = false;

    if (subsystems_initialized_) {
        ShutdownLumenPasses();
        sc_registration_done_ = false;
        sc_registration_deferred_frames_ = 0;
        if (scene_snapshot_) scene_snapshot_->MarkFullRebuild();
        InitializeLumenPasses();
        RefreshCandidateReceipt();
        if (borrowed_light_slots_ && !CanRecordFrame()) return false;
    }

    // B2（plan §6.2）：froxel fog 运行时开关/生命周期。Initialize 只在创建时
    // 读一次 grid config——参数编辑后需开关一次（off→on）重建以生效；
    // Lumen-only 的 dirty 不重建已存在的 froxel pass（避免每 tick 重建）。
    if (subsystems_initialized_) {
        if (settings_.quality.enable_froxel_fog && !froxel_fog_pass_) {
            froxel_fog_pass_ = std::make_unique<volume::FroxelFogPass>();
            if (!froxel_fog_pass_->Initialize(device_, render_width_, render_height_, settings_.froxel)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[FroxelFog] runtime re-init failed" << std::endl;
                froxel_fog_pass_.reset();
            }
        } else if (!settings_.quality.enable_froxel_fog && froxel_fog_pass_) {
            froxel_fog_pass_->Shutdown();
            froxel_fog_pass_.reset();
        }
    }
    return true;
}

// ============================================================================
// Subsystem Init / Shutdown
// ============================================================================

bool StandardRenderPipeline::WorldGIReady(bool allowPendingFit) const {
    return world_lights_enabled_ && !editor_mode_ && nanite::GPUDrivenDrawPipeline::Get().IsInitialized() &&
           (!world_bounce_requested_ || world_bounce_reference_.IsEnabled()) &&
           deferred_module_ && deferred_module_->GetPipeline() != handles::INVALID_PIPELINE &&
           surface_cache_pass_ && surface_cache_pass_->HasWorldLightPipeline() &&
           ((ddgi_pass_ && ddgi_pass_->IsInitialized()) || (allowPendingFit && ddgi_waiting_for_snapshot_)) &&
           gi_gather_module_ && gi_gather_module_->IsInitialized() &&
           sc_ddgi_module_ && sc_ddgi_module_->IsInitialized() && fusion_module_ && fusion_module_->IsInitialized();
}

void StandardRenderPipeline::SetEditorMode(bool enabled) {
    requested_editor_mode_ = enabled;
    editor_mode_ = enabled && debug_view_ == static_cast<u32>(PassDebugView::Off);
    if (forward_renderer_) forward_renderer_->SetEditorMode(editor_mode_);
}

void StandardRenderPipeline::SetPassDebugView(u32 view) {
    if (view >= static_cast<u32>(PassDebugView::Count)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[Pipeline] Invalid pass debug view " << view;
        return;
    }
    if (debug_view_ == view) return;
    debug_view_ = view;
    debug_view_fallback_warned_ = false;
    SetEditorMode(requested_editor_mode_);
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[Pipeline] PassDebugView → "
        << (GetPassDebugViewName(view) ? GetPassDebugViewName(view) : "?") << std::endl;
}

// ============================================================================
// 编辑器路径着色器自加载（无 SetShaderHandles 引导时的最小装配）
// ============================================================================
// 背景：编辑器（EngineDLL CreateStandardRenderPipeline）从不调用
// SetShaderHandles——blit/deferred/gi_gather/fusion 系句柄全部 INVALID，
// RG 输出链（含 FinalBlit）在编辑器 Render() 路径下从未真正装配过（运行时
// player 由构建系统注入，测试壳自装，均不受影响）。2026-09-20 pass view
// 功能首次暴露。此装配只补 INVALID 的句柄，显式注入仍优先。
// 模式仿 ForwardSceneRenderer::LoadShaderSource（Metal: MSL 源 + include
// 内联；Vulkan: 预编译 .spv）。刻意复制不共享——ForwardSceneRenderer 的
// helper 为文件内 static。

static std::string SelfLoadReadFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return {};
    std::stringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

static std::string SelfLoadResolve(const std::string& rel) {
    // 复用现成的 CWD 无关解析（PRIMAL_SHADER_ROOT → cwd 相对 → 自 cwd 与
    // exe 目录向上逐级）。
    return utils::ShaderRegistry::ResolveShaderPath(rel);
}

// 精简 include 内联（#include "X.metal" 递归展开，相对当前文件目录）。
static void SelfLoadInlineIncludes(std::string& source, const std::string& dir,
                                   std::set<std::string>& included, int depth) {
    if (depth > 8) return;
    std::string result;
    result.reserve(source.size() * 2);
    std::string::size_type pos = 0;
    while (true) {
        std::string::size_type lineEnd = source.find('\n', pos);
        std::string line = source.substr(pos,
            lineEnd == std::string::npos ? std::string::npos : lineEnd - pos);
        std::string trimmed = line;
        trimmed.erase(0, trimmed.find_first_not_of(" \t"));
        if (trimmed.rfind("#include", 0) != 0 || trimmed.find('<') != std::string::npos) {
            result += line;
            result += '\n';
        } else {
            auto q0 = trimmed.find('"');
            auto q1 = trimmed.rfind('"');
            if (q0 != std::string::npos && q1 > q0) {
                std::string name = trimmed.substr(q0 + 1, q1 - q0 - 1);
                if (included.insert(name).second) {
                    std::string resolvedPath = dir + name;
                    std::string inc = SelfLoadReadFile(resolvedPath);
                    if (inc.empty()) {
                        resolvedPath = SelfLoadResolve(std::string("Engine/Graphics/Metal/shaders/") + name);
                        inc = SelfLoadReadFile(resolvedPath);
                    }
                    if (inc.empty()) {
                        resolvedPath = SelfLoadResolve(std::string("Engine/Graphics/Metal/shaders/Lumen/") + name);
                        inc = SelfLoadReadFile(resolvedPath);
                    }
                    std::string incDir = dir;
                    if (!inc.empty()) {
                        auto slash = resolvedPath.find_last_of("/\\");
                        if (slash != std::string::npos) incDir = resolvedPath.substr(0, slash + 1);
                    }
                    SelfLoadInlineIncludes(inc, incDir, included, depth + 1);
                    result += inc;
                    result += '\n';
                }
            }
        }
        if (lineEnd == std::string::npos) break;
        pos = lineEnd + 1;
    }
    source = std::move(result);
}

static std::vector<u8> SelfLoadShaderSource(const char* file, rhi::RHIPlatform platform,
                                            ShaderStage stage, const char* metalDir) {
    if (platform == rhi::RHIPlatform::Vulkan || platform == rhi::RHIPlatform::D3D12) {
        // Vulkan: SPIR-V from the engine shader tree. D3D12: DXIL .cso
        // mirroring the same relative path (build_d3d12_shaders.py layout);
        // DXC bakes each HLSL entry into a separate file.
        // R13: 镜像映射（基座换替 + .spv→.cso）中央化到 ShaderRegistry::
        // ResolveShaderPath(platform, relPath)，本处不再内联拼 d3d12 路径。
        const char* suffix = (stage == ShaderStage::Vertex) ? ".vert.spv"
                           : (stage == ShaderStage::Pixel) ? ".frag.spv"
                           : ".spv";
        const std::string rel =
            std::string("Engine/Graphics/Vulkan/shaders/") + file + suffix;
        const std::string path =
            utils::ShaderRegistry::ResolveShaderPath(platform, rel);
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f.is_open()) return {};
        std::streamsize size = f.tellg();
        f.seekg(0);
        std::vector<u8> bytes(static_cast<size_t>(size));
        if (!f.read(reinterpret_cast<char*>(bytes.data()), size)) return {};
        return bytes;  // SPIR-V / DXIL，entry "main"
    }
    // Metal：MSL 源 + include 内联。目录由装配表给（DeferredLighting 系在
    // EngineTest/shaders/——与测试壳同源的完整版；Lumen compute 在引擎
    // 部署目录 Engine/Graphics/Metal/shaders/Lumen/）。
    std::string rel = std::string("EngineTest/shaders/") + metalDir + file;
    std::string path = SelfLoadResolve(rel);
    if (std::ifstream probe(path); !probe.good()) {
        // EngineTest/shaders 缺该文件时回退引擎部署目录。
        path = SelfLoadResolve(std::string("Engine/Graphics/Metal/shaders/") + metalDir + file);
    }
    std::string source = SelfLoadReadFile(path);
    if (source.empty()) return {};
    std::string dir = path.substr(0, path.find_last_of("/\\") + 1);
    std::set<std::string> included;
    included.insert(file);
    SelfLoadInlineIncludes(source, dir, included, 0);
    return std::vector<u8>(source.begin(), source.end());
}

// The auxiliary gather shader is deliberately opt-in and exact-match.  A
// value such as "10" or "true" must not silently switch the receiver audit
// pipeline on or change the production shader selection.
static bool IsExactGlossySourceAuditRequest() {
    const char* e = std::getenv("DDGI_GLOSSY_SOURCE_AUDIT");
    return e && e[0] == '1' && e[1] == '\0';
}

void StandardRenderPipeline::SelfLoadPipelineShaders() {
    if (!device_) return;
    const rhi::RHIPlatform platform = device_->GetPlatform();
    const bool metal = (platform == rhi::RHIPlatform::Metal);
    auto load = [&](const char* vulkanFile, const char* metalFile, const char* metalDir,
                    const char* metalEntry, ShaderStage stage, ShaderHandle& out,
                    const char* vulkanEntry = "main") {
        if (out != handles::INVALID_SHADER) return;
        auto bytes = SelfLoadShaderSource(metal ? metalFile : vulkanFile, platform,
                                          stage, metalDir);
        if (bytes.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[Pipeline] self-load source not found: "
                << (metal ? metalFile : vulkanFile) << std::endl;
            return;
        }
        // R11/VUID-00707: Vulkan 侧此前一律用入口 "main"，但 Lumen 预编 spv 的
        // OpEntryPoint 是功能名（DDGIGIGather=ddgi_gi_gather、
        // FusionIndirect=fusion_indirect 等）——十测 Windows 上 sc_card_radiance/
        // sc_probe_irradiance 自加载建计算管线时报 "No entrypoint found named
        // `main`"（72 条）。入口名随装配表逐行传入。
        // D3D12 入口已编入 .cso；Vulkan 按功能名选择模块中的入口。
        const char* entry = metal ? metalEntry
                        : (platform == rhi::RHIPlatform::D3D12) ? "main" : vulkanEntry;
        out = device_->CreateShader(bytes.data(), bytes.size(), stage, entry);
        if (out == handles::INVALID_SHADER) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[Pipeline] CreateShader failed: " << metalFile << " / " << metalEntry
                << " (bytes=" << bytes.size() << ")" << std::endl;
        }
    };

    // 装配表与测试壳一致（TestModularPipeline Metal 表 / TestVulkanSponzaRenderGraph Vulkan 表）。
    if (metal) {
        load("Forward/DeferredLighting", "DeferredLighting.metal", "", "vertexMain",
             ShaderStage::Vertex, blit_vs_);
        deferred_vs_ = blit_vs_;
        load("Forward/DeferredLighting", "DeferredLighting.metal", "", "fragmentLighting_gpuDrivenEnvironment",
             ShaderStage::Pixel, deferred_ps_);
        load("Forward/Blit", "DeferredLighting.metal", "", "fragmentBlitLDR",
             ShaderStage::Pixel, blit_ps_);
        load("ShadowFilter.comp", "ShadowFilter.metal", "", "shadow_filter_compute",
             ShaderStage::Compute, shadow_filter_shader_);
        load("Lumen/DDGIGIGather.comp", "DDGIGIGather.metal", "Lumen/", "ddgi_gi_gather",
             ShaderStage::Compute, gi_gather_shader_);
        load("Lumen/FusionIndirect", "DeferredLighting.metal", "", "fragmentFusionIndirect",
             ShaderStage::Pixel, fusion_indirect_ps_);
        load("Lumen/FusionComposite", "DeferredLighting.metal", "", "fragmentFusionEnvironment",
             ShaderStage::Pixel, fusion_composite_ps_);
        load("Lumen/DDGICardRadianceAvg.comp", "DDGICardRadianceAvg.metal", "Lumen/",
             "ddgi_card_radiance_avg_measured", ShaderStage::Compute, sc_card_radiance_shader_);
        load("Lumen/DDGIProbeIrradianceFromCards.comp", "DDGIProbeIrradianceFromCards.metal", "Lumen/",
             "ddgi_probe_irradiance_from_cards", ShaderStage::Compute, sc_probe_irradiance_shader_);
    } else if (platform == rhi::RHIPlatform::Vulkan || platform == rhi::RHIPlatform::D3D12) {
        // D3D12 走与 Vulkan 相同的装配表（flat binding 同形）；差异只在
        // SelfLoadShaderSource 的字节来源（.cso 镜像）与入口名（恒 "main"）。
        load("Forward/DeferredLighting", nullptr, nullptr, "deferred_vs", ShaderStage::Vertex, deferred_vs_);
        load("Forward/DeferredLighting", nullptr, nullptr, "deferred_ps", ShaderStage::Pixel, deferred_ps_);
        load("Forward/Blit", nullptr, nullptr, "blit_vs", ShaderStage::Vertex, blit_vs_);
        load("Forward/Blit", nullptr, nullptr, "blit_ps", ShaderStage::Pixel, blit_ps_);
        load("ShadowFilter", nullptr, nullptr, "shadow_filter", ShaderStage::Compute, shadow_filter_shader_);
        // Even an inactive SDF branch changes rounding on other MoltenVK
        // paths. Keep their original gather module and descriptor layout.
        const auto* rayMode = std::getenv("DDGI_RAY_SAMPLE");
        const bool sdfGather = platform == rhi::RHIPlatform::Vulkan && rayMode && std::atoi(rayMode) == 8;
        load(lumen::UseSurfaceTransport(platform, settings_.lumen) ? "Lumen/DDGIGIGather_transport.comp" :
             sdfGather ? "Lumen/DDGIGIGather_sdf.comp" : "Lumen/DDGIGIGather.comp",
             nullptr, nullptr, "gi_gather", ShaderStage::Compute, gi_gather_shader_,
             "ddgi_gi_gather");
        load(lumen::UseSurfaceTransport(platform, settings_.lumen) ? "Lumen/FusionIndirect_transport" : "Lumen/FusionIndirect",
             nullptr, nullptr, "fusion_indirect", ShaderStage::Pixel, fusion_indirect_ps_,
             "fusion_indirect");
        load("Lumen/FusionComposite", nullptr, nullptr, "fusion_composite", ShaderStage::Pixel, fusion_composite_ps_,
             "fusion_composite");
        load("Lumen/DDGICardRadianceAvg.comp", nullptr, nullptr, "sc_card_radiance",
             ShaderStage::Compute, sc_card_radiance_shader_, "ddgi_card_radiance_avg");
        load("Lumen/DDGIProbeIrradianceFromCards.comp", nullptr, nullptr, "sc_probe_irradiance",
             ShaderStage::Compute, sc_probe_irradiance_shader_, "ddgi_probe_irradiance_from_cards");
    }
    u32 loaded = 0;
    for (ShaderHandle h : {deferred_vs_, deferred_ps_, blit_vs_, blit_ps_,
                           gi_gather_shader_, fusion_indirect_ps_,
                           fusion_composite_ps_, sc_card_radiance_shader_,
                           sc_probe_irradiance_shader_}) {
        if (h != handles::INVALID_SHADER) ++loaded;
    }
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[Pipeline] self-loaded pipeline shaders: " << loaded << "/9" << std::endl;
}

bool StandardRenderPipeline::NeedsSurfaceLighting() const {
    if (NeedsGlossyProbeIrradiance() || NeedsWorldRadianceCache()) return true;
    const char* noDirect = std::getenv("PRIMAL_SPGI_SC_NODIRECT");
    return (noDirect && std::strcmp(noDirect, "1") == 0) ||
           std::getenv("DDGI_SC_COMPONENTS") || std::getenv("DDGI_SC_WRITER_SNAPSHOT") ||
           std::getenv("PRIMAL_F350_SC_ATLAS") || std::getenv("SC_DUMP_CARDS") || std::getenv("SC_VIS_DUMP") ||
           std::getenv("SC_DEPTH_STATS") || std::getenv("SC_RAY_ORACLE_PREFIX") ||
           (std::getenv("LUMEN_COMPARE_DIR") &&
            (lumencompare::Selected("SurfaceCache.Shadow") || lumencompare::Selected("SurfaceCache.IndirectTrace") ||
             lumencompare::Selected("SurfaceCache.IndirectResolve") || lumencompare::Selected("SurfaceCache.IndirectReconstruct")));
}

bool StandardRenderPipeline::NeedsWorldRadianceCache() const {
    // Only the optional screen probes, offscreen specular, or probe diagnostics consume WRC.
    // The near/far DDGI gather remains active and supplies independent glossy irradiance.
    return !world_bounce_reference_.ReusesStaticInputs() || neural_capture_module_ || neural_denoise_module_ ||
           neural_nr_module_ || refl_specular_pass_ || IsWRCProbeDebugEnabled() || lumen::WRCDumpEnabled();
}

bool StandardRenderPipeline::NeedsFarProbeUpdates() const {
    if (!lumen::GIDebug().ddgi_far_volume) return false;
    // Measured gather has origins and depth moments only for volume zero.
    // A finer secondary volume could still win the selection test, so keep
    // custom layouts and explicit diagnostic/field consumers on the full path.
    const bool nearOnly = ddgi_pass_ && lumen::UseSurfaceTransport(device_->GetPlatform(), settings_.lumen) &&
        settings_.lumen.volume_overrides.empty() && ddgi_volume_count_ == 2 && ddgi_volumes_[1] &&
        ddgi_volumes_[1]->GetParams().probe_spacing >= ddgi_pass_->GetParams().probe_spacing &&
        lumen::GIDebug().probe_vis == lumen::GIDebugParams::ProbeVisMode::Off &&
        !std::getenv("PRIMAL_DDGI_TRANSPORT_FULL_FIELD") &&
        !std::getenv("PRIMAL_DDGI_FAR_UPDATE_BUDGET") && !std::getenv("DDGI_DUMP") &&
        !std::getenv("PRIMAL_F350_GI_BINDINGS");
    return (!nearOnly && !world_bounce_reference_.ReusesStaticInputs()) ||
           std::getenv("PRIMAL_VK_BOUNCE_KEEP_PRODUCERS") ||
           !ddgi_pass_ || !ddgi_pass_->UsesMeasuredVisibility() ||
           debug_view_ || IsProbeSphereDebugEnabled() || neural_capture_module_ || neural_denoise_module_ ||
           neural_nr_module_ || (std::getenv("LUMEN_COMPARE_DIR") && lumencompare::Selected("LumenDDGI_Far"));
}

void StandardRenderPipeline::ConfigureGatherVolumes(GIGatherInputs& inputs) const {
    inputs.ddgi_pass = ddgi_pass_.get();
    // GIGather also accepts a legacy far pointer. Leave both aliases empty
    // when there was no producer, or it will silently copy a stale volume.
    inputs.volume_count = NeedsFarProbeUpdates() ? ddgi_volume_count_ : std::min(1u, ddgi_volume_count_);
    for (u32 vi = 0; vi < inputs.volume_count && vi < GIGatherInputs::kMaxVolumes; ++vi) {
        if (ddgi_volumes_[vi])
            inputs.volume_views[vi] = ddgi_volumes_[vi]->GetVolumeView(static_cast<u32>(frameCount_));
    }
    if (inputs.volume_count > 1) {
        inputs.ddgi_far_pass = ddgi_volumes_[1].get();
        inputs.far_volume_view = inputs.volume_views[1];
    }
}

bool StandardRenderPipeline::NeedsGlossyProbeIrradiance() const {
    // When valid IBL specular cubemaps and measured environment visibility are active,
    // FusionComposite sets environmentWeight = 1.0 on every evaluated geometry pixel,
    // multiplying ddgiGlossy by zero (while GIGather still supplies NoV in alpha).
    if (!world_bounce_reference_.ReusesStaticInputs() || std::getenv("PRIMAL_VK_BOUNCE_KEEP_PRODUCERS") ||
        !EnvironmentVisibilityRequested(device_) ||
        ibl_irradiance_ == handles::INVALID_RESOURCE || ibl_irradiance_ == 0 ||
        ibl_prefilter_ == handles::INVALID_RESOURCE || ibl_prefilter_ == 0 ||
        ibl_brdf_lut_ == handles::INVALID_RESOURCE || ibl_brdf_lut_ == 0 ||
        !deferred_module_ || !fusion_module_ || !fusion_module_->IsInitialized() || !lumen::GIDebug().fusion ||
        !(settings_.quality.enable_ssr || settings_.quality.enable_ssgi || settings_.quality.enable_screen_probes)) return true;
    if ((lightmap_module_ && lightmap_module_->IsActive()) || pendingAsyncLightmapLoad_.load() ||
        debug_view_ || IsProbeSphereDebugEnabled() || refl_specular_pass_ ||
        neural_capture_module_ || neural_denoise_module_ || neural_nr_module_) return true;
    return std::getenv("PRIMAL_LIGHTING_DEBUG") || std::getenv("PRIMAL_SHADOW_VIS_DEBUG") ||
           std::getenv("GI_LADDER_DUMP") || std::getenv("PRIMAL_GI_ROI_AUDIT") ||
           std::getenv("DDGI_DUMP") || std::getenv("DDGI_GATHER_AUDIT") || std::getenv("PRIMAL_F350_GI_BINDINGS") ||
           (std::getenv("LUMEN_COMPARE_DIR") &&
            (lumencompare::Selected("LumenDDGI") || lumencompare::Selected("SC_DDGI_Integration") ||
             lumencompare::Selected("SCDDGI.CardAvgInputs") || lumencompare::Selected("SCDDGI.CardAvgOutput") ||
             lumencompare::Selected("SCDDGI.InjectInputs") || lumencompare::Selected("SCDDGI.InjectOutput") ||
             lumencompare::Selected("SurfaceCache.LightEval") || lumencompare::Selected("SurfaceCache.DirectReference") ||
             lumencompare::Selected("SurfaceCache.Policy") || lumencompare::Selected("SurfaceCache.WorldLights") ||
             lumencompare::Selected("SurfaceCache.LightCandidates")));
}

void StandardRenderPipeline::SetScreenSpaceAOSuspended(bool suspended) {
    if (suspended == screen_space_ao_suspended_) return;
    screen_space_ao_suspended_ = suspended;
    if (suspended && ssao_pass_) ssao_pass_->InvalidateSubmittedFilter();
}

bool StandardRenderPipeline::NeedsScreenSpaceAO(bool synchronous) const {
    if (screen_space_ao_suspended_) return false;
    // In world mode the measured reflection lobe uses material AO, and the
    // one-bounce diffuse already includes geometric visibility. Neither samples SSAO.
    // In the synchronous Vulkan world path Fusion writes the final indirect
    // color without SSAO. The borrowed path may still sample the prior filter.
    const bool worldFusion = synchronous && !p0rg::active && UsesWorldSurfaceMaterials() && WorldGIReady() &&
        !world_shadow_pages_ && deferred_module_->UsesWorldShadowQueriesOnly() &&
        settings_.quality.IsPassEnabled(RenderPassID::DeferredLighting) &&
        !std::getenv("GI_ROI_AUDIT") && !std::getenv("PRIMAL_P3_RG_AUDIT") &&
        !std::getenv("PRIMAL_F350_GI_BINDINGS") && ssao_pass_ && !ssao_pass_->IsTransientRequested() &&
        fusion_module_->GetFusionOutput(static_cast<u32>(frameCount_)) != rhi::handles::INVALID_RESOURCE;
    if ((!worldFusion && !world_bounce_reference_.ReusesStaticInputs()) || std::getenv("PRIMAL_VK_BOUNCE_KEEP_PRODUCERS") ||
        !EnvironmentVisibilityRequested(device_) ||
        !fusion_module_ || !fusion_module_->IsInitialized() || !lumen::GIDebug().fusion ||
        !(settings_.quality.enable_ssr || settings_.quality.enable_ssgi || settings_.quality.enable_screen_probes)) return true;
    if ((lightmap_module_ && lightmap_module_->IsActive()) || pendingAsyncLightmapLoad_.load() ||
        debug_view_ || neural_capture_module_ || neural_denoise_module_ || neural_nr_module_) return true;
    return std::getenv("PRIMAL_LIGHTING_DEBUG") || std::getenv("PRIMAL_SHADOW_VIS_DEBUG") ||
           std::getenv("GI_LADDER_DUMP") || std::getenv("PRIMAL_GI_ROI_AUDIT") ||
           (std::getenv("LUMEN_COMPARE_DIR") && lumencompare::Selected("LumenSSAO"));
}

struct GatherBase {
    u32 width, height;
    bool fromRender;
};

static GatherBase GatherDimensions(u32 w, u32 h, u32 logicalW, u32 logicalH) {
    // DDGI gather 的像素预算同样按逻辑视口派生：render_scale 是光栅超采样
    // 旋钮，而 gather 着色器用 uv × textureSize(gbuffer) 采样接收面，本来
    // 就与源分辨率解耦。PRIMAL_DDGI_GATHER_BASE=render 可回到旧行为。
    static const bool s_gatherRenderBase = [] {
        const char* e = std::getenv("PRIMAL_DDGI_GATHER_BASE");
        return e && std::strcmp(e, "render") == 0;
    }();
    static const u32 s_gatherBaseDiv = [] {
        const char* e = std::getenv("PRIMAL_DDGI_GATHER_BASE_DIV");
        // Default 2 => gather grid = ceil(logical/2)/2 = 320x180 at 720p
        // logical. Measured on the user's SponzaTangentFrames + measured
        // geometry profile: 9.5 ms vs 19.5 (div 1) vs 66 (render base),
        // image delta 0.26-0.94% mean. PRIMAL_DDGI_GATHER_BASE_DIV=1
        // restores the 640x360 grid, =render restores the old 1280x720.
        const long v = e ? std::atol(e) : 2;
        return static_cast<u32>(v >= 1 && v <= 4 ? v : 1);
    }();
    const u32 gatherBaseW = (s_gatherRenderBase ? w : (logicalW ? logicalW : w)) / s_gatherBaseDiv;
    const u32 gatherBaseH = (s_gatherRenderBase ? h : (logicalH ? logicalH : h)) / s_gatherBaseDiv;
    return {gatherBaseW, gatherBaseH, s_gatherRenderBase};
}

static u32 ScreenProbeSpacing(u32 width, u32 logicalWidth, u32 spacing) {
    // Probe spacing is a SCREEN-SPACE quality metric, so it must be measured
    // in logical pixels, not render pixels. render_scale is a raster
    // supersampling knob (High/Ultra = 2.0); feeding it the raw spacing made
    // the probe grid scale with the supersample factor (320x180 probes
    // instead of 160x90 at 720p logical) and cost 19.1ms of a 110ms frame.
    // The place kernel multiplies the grid index by this spacing in render
    // texels, so scaling it here keeps placement covering the full screen
    // while restoring the 1280x720-tuned probe density.
    // PRIMAL_SPGI_SPACING_MODE=render restores the pre-2026-11-11 behaviour
    // (spacing counted in render pixels, so render_scale multiplied the
    // probe grid). Default 'logical' keeps the screen-space metric.
    static const bool s_spgiRenderSpacing = [] {
        const char* e = std::getenv("PRIMAL_SPGI_SPACING_MODE");
        return e && std::strcmp(e, "render") == 0;
    }();
    return s_spgiRenderSpacing ? spacing : [&] {
        const u32 logical = logicalWidth ? logicalWidth : width;
        const u64 spaced = static_cast<u64>(width) * spacing;
        const u64 scaled = std::max<u64>(1, (spaced + logical - 1) / logical);
        return static_cast<u32>(std::min<u64>(scaled, 64));
    }();
}

// Called before the Player opens a command buffer. Resize the screen passes
// together and keep the geometry, shadow atlas and world-space light caches.
bool StandardRenderPipeline::PrepareViewportResources() {
    if (!resize_world_view_) return true;
    const u32 w = render_width_, h = render_height_;
    if (w < 2 || h < 2 || !DrainResourceSubmissions()) return false;
    auto& draw = nanite::GPUDrivenDrawPipeline::Get();
    if (!draw.Resize(w, h)) return false;
    if (hzb_system_) {
        if (!hzb_system_->Resize(w, h)) return false;
        culling_pipeline_->SetHZBSystem(hzb_system_.get());
    }
    if (!depth_history_->Resize(w, h) || !color_history_->Resize(w, h)) return false;

    const auto base = GatherDimensions(w, h, logical_width_, logical_height_);
    if (!shadow_module_->Resize(w, h) || !deferred_module_->Resize(w, h) ||
        !fusion_module_->Resize(w, h) || !gi_gather_module_->Resize(base.width, base.height)) return false;
    if (environment_visibility_module_ && environment_visibility_module_->IsInitialized()) {
        const auto div = EnvironmentVisibilityTargetDivisor();
        if (!environment_visibility_module_->Resize(w, h, std::max(1u, logical_width_ / div),
                                                          std::max(1u, logical_height_ / div))) return false;
    }
    if (world_bounce_requested_ && !world_bounce_reference_.Resize(w, h)) return false;
    if (ssao_pass_ && !ssao_pass_->Resize(w, h)) return false;
    if (ssgi_pass_ && !ssgi_pass_->Resize(w, h)) return false;
    if (screen_probe_pass_ && !screen_probe_pass_->Resize(
            w, h, ScreenProbeSpacing(w, logical_width_, settings_.lumen.screen_probes_spacing))) return false;
    if (refl_specular_pass_ && !refl_specular_pass_->Resize(w, h)) return false;
    if (lightmap_module_ && !lightmap_module_->Resize(w, h)) return false;
    if (volume_pass_ && !volume_pass_->Resize(w, h)) return false;
    if (volume_renderer_ && !volume_renderer_->Resize(w, h)) return false;
    if (froxel_fog_pass_ && !froxel_fog_pass_->Resize(w, h)) return false;
    if (fluid_render_pass_ && !fluid_render_pass_->Matches(device_, w, h) &&
        !fluid_render_pass_->Resize(w, h)) return false;

    // Even an unchanged camera must not reproject a slot from the old grid.
    prev_matrices_valid_ = false;
    resize_world_view_ = false;
    return true;
}

void StandardRenderPipeline::InitializeSubsystems() {
#ifndef __EMSCRIPTEN__
    // 编辑器路径（无 SetShaderHandles 引导）先自加载 RG 必需着色器，
    // 否则 blit/deferred/gi_gather/fusion 系模块全部 INVALID、RG 输出链空转。
    const auto wlPlatform = device_->GetPlatform();
    world_lights_enabled_ = ((product_world_gi_ || editor_world_lights_) &&
                             (wlPlatform == RHIPlatform::Vulkan || wlPlatform == RHIPlatform::Metal ||
                              wlPlatform == RHIPlatform::D3D12)) ||
                            (!force_legacy_lighting_for_test_ && WantsWorldLights(wlPlatform));
    u32 bounceSamples = 0;
    const char* bounceSamplesOpt = std::getenv("PRIMAL_WORLD_BOUNCE_SAMPLES");
    if (!bounceSamplesOpt) bounceSamplesOpt = std::getenv("PRIMAL_VK_WORLD_BOUNCE_SAMPLES");
    if (bounceSamplesOpt) {
        for (u32 count : {64u, 128u, 256u, 512u}) {
            if (std::to_string(count) == bounceSamplesOpt) bounceSamples = count;
        }
    }
    if (const char* option = std::getenv("PRIMAL_VK_WORLD_BOUNCE_REFERENCE");
        option && std::strcmp(option, "1") == 0) bounceSamples = 2048;
    world_bounce_requested_ = world_lights_enabled_ && bounceSamples != 0;
    play_diffuse_ = FusionInputs::RequiredDiffuse::Any;
    if (wlPlatform == RHIPlatform::Vulkan && UsesWorldSurfaceMaterials() &&
        std::getenv("PRIMAL_SPGI_ENABLE")) {
        const bool useProbes = !editor_mode_ && !world_bounce_requested_ && settings_.quality.enable_screen_probes;
        settings_.quality.enable_screen_probes = useProbes;
        settings_.lumen.axes.use_screen_probes = useProbes;
        settings_.ssr.dielectric_max_roughness = 0.5f;
        using Required = FusionInputs::RequiredDiffuse;
        play_diffuse_ = world_bounce_requested_ ? Required::WorldBounce
                      : useProbes ? Required::ScreenProbeAndDDGI : Required::ScreenAndProbes;
    }
    if (world_bounce_requested_) {
        const bool isMetalBounce = wlPlatform == RHIPlatform::Metal;
        auto bytes = SelfLoadShaderSource(isMetalBounce ? "WorldBounceReference.metal" : "Lumen/WorldBounceReference.comp",
                                          wlPlatform, ShaderStage::Compute, isMetalBounce ? "Lumen/" : "");
        const auto shader = bytes.empty() ? handles::INVALID_SHADER
            : device_->CreateShader(bytes.data(), bytes.size(), ShaderStage::Compute,
                                    isMetalBounce ? "worldBounceReference" : "main");
        u32 spacing = 16;
        const char* spacingOpt = std::getenv("PRIMAL_WORLD_BOUNCE_SPACING");
        if (!spacingOpt) spacingOpt = std::getenv("PRIMAL_VK_WORLD_BOUNCE_SPACING");
        if (spacingOpt && bounceSamples < 2048) {
            for (u32 value : {32u,48u,64u}) if (std::to_string(value)==spacingOpt) spacing = value;
        }
        auto reconstruct = handles::INVALID_SHADER;
        if (spacing > 16) {
            auto code = SelfLoadShaderSource(isMetalBounce ? "WorldBounceReconstruct.metal" : "Lumen/WorldBounceReconstruct.comp",
                                             wlPlatform, ShaderStage::Compute, isMetalBounce ? "Lumen/" : "");
            if (!code.empty()) reconstruct = device_->CreateShader(code.data(), code.size(), ShaderStage::Compute,
                                                                   isMetalBounce ? "worldBounceReconstruct" : "main");
        }
        if (!world_bounce_reference_.Initialize(*device_,shader,render_width_,render_height_,bounceSamples,spacing,reconstruct))
            PRIMAL_LOG_STREAM(Error,"Render") << "[WorldBounceReference] initialization failed";
    }
    const auto shadowMode = GetWorldShadowMode(wlPlatform);
    world_shadow_map_ = world_lights_enabled_ && shadowMode == WorldShadowMode::Map;
    world_shadow_pages_ = 0;
    const char* shadowPagesOpt = std::getenv("PRIMAL_LIGHT_SHADOW_PAGES");
    if (!shadowPagesOpt) shadowPagesOpt = std::getenv("PRIMAL_VK_LIGHT_SHADOW_PAGES");
    if (world_lights_enabled_ && shadowMode != WorldShadowMode::Exact && shadowPagesOpt) {
        char* end = nullptr;
        long requested = std::strtol(shadowPagesOpt, &end, 10);
        if (end != shadowPagesOpt && !*end && requested >= 0 && requested <= WorldShadowAtlas::kPages)
            world_shadow_pages_ = static_cast<u32>(requested);
    }
    if (world_shadow_map_) {
        // The same atlas layout binds the four sun depths even with no local
        // light. Reserve a full cube by default. Unassigned lights use BVH.
        if (!world_shadow_pages_) world_shadow_pages_ = 6;
        PRIMAL_LOG_STREAM(Info, "Render") << "[WorldShadowMap] pages=" << world_shadow_pages_
            << " force_redraw=" << ForceWorldShadowRedraw();
    }
    SelfLoadPipelineShaders();
    rhi::ShaderHandle glossySourceAuditShader = rhi::handles::INVALID_SHADER;
    if (device_->GetPlatform() == rhi::RHIPlatform::Vulkan &&
        IsExactGlossySourceAuditRequest()) {
        const char* gatherAuditPrefix = std::getenv("DDGI_GATHER_AUDIT");
        if (!gatherAuditPrefix || !gatherAuditPrefix[0]) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[DDGI_GLOSSY_SOURCE_AUDIT] requested without DDGI_GATHER_AUDIT prefix"
                << std::endl;
        } else {
            // Keep the normal gather CS loaded above.  The source variant is
            // a separate opt-in module shader; a missing variant stays invalid
            // so GIGatherModule fails closed instead of silently using the
            // normal CS.
            auto bytes = SelfLoadShaderSource("Lumen/DDGIGIGather_source.comp",
                                              device_->GetPlatform(),
                                              ShaderStage::Compute, nullptr);
            if (!bytes.empty()) {
                glossySourceAuditShader = device_->CreateShader(
                    bytes.data(), bytes.size(), ShaderStage::Compute, "ddgi_gi_gather");
            }
            if (glossySourceAuditShader == rhi::handles::INVALID_SHADER) {
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[DDGI_GLOSSY_SOURCE_AUDIT] requested source shader is unavailable"
                    << std::endl;
            }
        }
    }
    // --- Meshlet/Nanite subsystems (not yet ported to WASM/Dawn WGSL) ---
    // The WFC demo runs in editor mode (ForwardSceneRenderer path) which is
    // self-contained and does not touch any of the subsystems below. Skipping
    // their init avoids cascading pipeline-creation failures from missing
    // meshlet WGSL shaders (ClusterBinning, VisibilityBuffer, etc.).
    //
    // iOS（LiveScanRelighting，2026-11-27）：Nanite 全家族的 Metal 着色器仍从
    // 桌面 dev 绝对路径读 .metal 源码（GPUDrivenDrawPipeline.cpp /
    // GPUCullingPipeline.cpp / GlobalSDF SDF_SHADER_DIR / DepthHistoryManager），
    // App bundle 不含这些文件——真机必然加载失败；模拟器更糟：能读到 Mac 上
    // 的源文件，触发 newLibraryWithSource 运行时编译（分钟级 900% CPU 卡死）。
    // M1 场景为内置几何（GPU-driven 路径 instances=0 无工作），整栈跳过；
    // 后续里程碑把 Nanite 内核并入 shader blob 后再按能力开启。下游消费点
    // （culling_pipeline_ / hzb_system_ / streaming_manager_ / depth_history_ /
    // globalSDF）全部已判空或 IsInitialized() 守卫，置空即安全降级。
#if defined(PRIMAL_IOS)
    constexpr bool kNaniteSubsystemsEnabled = false;
#else
    constexpr bool kNaniteSubsystemsEnabled = true;
#endif
    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
    if (kNaniteSubsystemsEnabled && !gpuDraw.IsInitialized()) {
        nanite::BinningConfig binningConfig{};
        nanite::VisibilityBufferConfig visConfig{};
        visConfig.player_world_materials = UsesWorldSurfaceMaterials();
        visConfig.enable_world_albedo_mips = settings_.quality.enable_world_albedo_mips;
        visConfig.width = render_width_;
        visConfig.height = render_height_;
        gpuDraw.Initialize(device_, binningConfig, visConfig);
    }

    if (kNaniteSubsystemsEnabled) {
        // Culling pipeline (singleton)
        culling_pipeline_ = &nanite::GPUCullingPipeline::Get();
        if (!culling_pipeline_->IsInitialized()) {
            culling_pipeline_->Initialize(device_);
            culling_pipeline_->SetGPUDrawPipeline(&gpuDraw);
        }
        gpuDraw.SetCullingPipeline(culling_pipeline_);

        // HZB
        hzb_system_ = std::make_unique<nanite::HZBSystem>();
        nanite::HZBSystem::Config hzbCfg{};
        hzbCfg.max_width = render_width_;
        hzbCfg.max_height = render_height_;
        hzbCfg.min_mip_size = 8;
        hzbCfg.generate_on_gpu = true;
        if (!hzb_system_->Initialize(device_, hzbCfg)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[StandardPipeline] HZB unavailable" << std::endl;
            hzb_system_.reset();
        }
        gpuDraw.SetHZBSystem(hzb_system_.get());
        culling_pipeline_->SetHZBSystem(hzb_system_.get());

        nanite::NaniteStreamingConfig streamCfg{};
        streamCfg.on_demand_page_pool = track_resource_submissions_ && p1_candidate_requested_.onDemandNanite;
        streamCfg.enable_meshlet_page_draw = track_resource_submissions_ && meshlet_page_draw_;
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
        const char* dagStreamingEnv = std::getenv("PRIMAL_DAG_STREAMING");
        const bool wantDagStreaming = dagStreamingEnv && std::strcmp(dagStreamingEnv, "1") == 0;
        if (wantDagStreaming && device_->GetPlatform() != rhi::RHIPlatform::Dawn) {
            streamCfg.enable_dag_streaming = true;
            if (const char* budgetMb = std::getenv("PRIMAL_DAG_STREAM_BUDGET_MB")) {
                const int mb = std::atoi(budgetMb);
                if (mb > 0) streamCfg.dag_payload_budget_bytes = static_cast<u64>(mb) * 1024ull * 1024ull;
            }
        }
#endif
        auto manager = std::make_unique<nanite::NaniteStreamingManager>();
        manager->SetResourceLedger(&resource_ledger_);
        if (manager->Initialize(device_, streamCfg)) {
            streaming_manager_ = manager.release();
            gpuDraw.SetDagStreamingManager(streaming_manager_);
        } else {
            PRIMAL_LOG_STREAM(Error, "Render") << "Nanite streaming initialization failed, using global meshlets";
        }
        RefreshCandidateReceipt();
    }

    // Resource manager (needed by RenderSceneSnapshot::ExtractSceneData)
    auto& resourceManager = nanite::NaniteResourceManager::Get();
    resourceManager.Initialize(device_);
    if (streaming_manager_) streaming_manager_->SetNaniteResourceManager(&resourceManager);

    // Depth/Color history — use default config then override fields
    depth_history_ = std::make_unique<nanite::DepthHistoryManager>();
    if (kNaniteSubsystemsEnabled) {
        nanite::DepthHistoryManager::Config cfg;
        cfg.width = render_width_;
        cfg.height = render_height_;
        depth_history_->Initialize(device_, cfg);
    }

    color_history_ = std::make_unique<nanite::ColorHistoryManager>();
    {
        nanite::ColorHistoryManager::Config cfg;
        cfg.width = render_width_;
        cfg.height = render_height_;
        color_history_->Initialize(device_, cfg);
    }

    // Scene snapshot
    scene_snapshot_ = std::make_unique<RenderSceneSnapshot>();
    scene_snapshot_->Initialize(device_);

    // Global SDF — use larger cascades to cover the full Sponza scene.
    //（iOS：GlobalSDF 的 Metal 着色器同样走桌面 dev 路径 .metal 源码，
    // 随 Nanite 栈一并跳过；per-frame Update 等消费点已有 IsInitialized 守卫。）
    auto& globalSDF = nanite::GlobalSDF::Get();
    if (kNaniteSubsystemsEnabled && !globalSDF.IsInitialized()) {
        // SDF cascade tuned for Sponza: voxel 1.0 × res 80 = 80 units cascade 0
        nanite::GlobalSDFConfig sdfConfig;
        sdfConfig.cascade_count = 3;
        sdfConfig.base_resolution = 80;
        sdfConfig.cascade_scale_factor = 2;
        sdfConfig.voxel_size_base = 1.0f;
        globalSDF.Initialize(device_, sdfConfig);
    }

    // Initialize GlobalSDF voxelization pipeline from Nanite mesh buffers.
    // This enables DDGI SDF ray tracing — without it, SDF cascades are empty
    // and DDGI trace produces no directional indirect light.
    if (globalSDF.IsInitialized() && gpuDraw.IsInitialized()) {
        nanite::SDFVoxelizationResources voxResources;
        voxResources.vertex_buffer = gpuDraw.GetGlobalVertexBuffer();
        voxResources.meshlet_buffer = gpuDraw.GetGlobalMeshletBuffer();
        voxResources.meshlet_vertices_buffer = gpuDraw.GetGlobalMeshletVerticesBuffer();
        voxResources.meshlet_triangles_buffer = gpuDraw.GetGlobalMeshletTrianglesBuffer();
        voxResources.instance_data_buffer = gpuDraw.GetVoxelInstanceBuffer();
        voxResources.num_instances = 0;
        PRIMAL_LOG_STREAM(Error, "Render") << "[SDF_INIT] vb=" << voxResources.vertex_buffer
                  << " mb=" << voxResources.meshlet_buffer
                  << " ready_before=" << globalSDF.IsVoxelizationReady() << std::endl;
        globalSDF.InitVoxelization(voxResources);
        PRIMAL_LOG_STREAM(Error, "Render") << "[SDF_INIT] ready_after=" << globalSDF.IsVoxelizationReady() << std::endl;
    }

    // PCG SDF readback — matches cascade 0 resolution
    if (globalSDF.IsInitialized()) {
        pcg_sdf_readback_initialized_ = pcg_sdf_readback_.Initialize(device_, globalSDF.GetCascade(0).resolution);
    }

    // GPU Mesher (Phase 9.3a) — singleton bound to device; PCG MarchingCubesNode
    // queries IsReady() and falls back to CPU if false.
    pcg::GPUMesher::Get().Initialize(device_);

    // --- Shaders are NOT compiled here ---
    // The caller must set shader handles via SetShaderHandles() before Render().
    // Modules that receive INVALID_SHADER handles will skip their passes gracefully.

    // --- Initialize pipeline modules ---
    const char* screenCacheOption = std::getenv("PRIMAL_VK_SUN_SCREEN_CACHE");
    bool screenCache = !world_shadow_map_ && screenCacheOption && std::strcmp(screenCacheOption, "1") == 0 &&
                       device_->GetPlatform() == RHIPlatform::Vulkan && device_->SupportsFragmentStorageWrites();
    shadow_module_ = std::make_unique<ShadowMapModule>();
    shadow_module_->Initialize(device_, &gpuDraw, render_width_, render_height_, 1000, 10000,
                               UsesWorldSurfaceMaterials() && screenCache && !world_shadow_pages_);
    shadow_module_->SetVSMEnabled(std::getenv("PRIMAL_VSM_SHADOWS") && !std::getenv("PRIMAL_SHADOW_PCSS"));
    if (shadow_filter_shader_ != handles::INVALID_SHADER) {
        shadow_module_->InitializeShadowFilter(shadow_filter_shader_);
    }

    // Planar reflection (Mirror) — fails soft: if shader loading fails the
    // module stays invalid and the frame simply skips the mirror passes.
    reflection_module_ = std::make_unique<PlanarReflectionModule>();
    if (!reflection_module_->Initialize(device_, &gpuDraw, 10000)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[StandardRenderPipeline] PlanarReflection init failed — mirror disabled" << std::endl;
        reflection_module_->Shutdown();
        reflection_module_.reset();
    }

    deferred_module_ = std::make_unique<DeferredLightingModule>();
    const char* auditOption = std::getenv("PRIMAL_VK_SUN_SCREEN_AUDIT");
    const bool screenAudit = screenCache && world_shadow_pages_ && auditOption && std::strcmp(auditOption, "1") == 0;
    if (world_lights_enabled_) {
        if (device_->GetPlatform() == RHIPlatform::Metal) {
            auto bytes = SelfLoadShaderSource("DeferredLighting_world.metal", RHIPlatform::Metal, ShaderStage::Pixel, "Forward/");
            const char* entry = world_shadow_pages_ ? "fragmentLighting_world_atlas" : "fragmentLighting_world";
            world_light_shader_ = bytes.empty() ? handles::INVALID_SHADER
                : device_->CreateShader(bytes.data(), bytes.size(), ShaderStage::Pixel, entry);
            screenCache = false;
        } else {
            auto loadWorldShader = [&](const char* name) {
                auto bytes = SelfLoadShaderSource(name, device_->GetPlatform(), ShaderStage::Pixel, "");
                return bytes.empty() ? handles::INVALID_SHADER :
                       device_->CreateShader(bytes.data(), bytes.size(), ShaderStage::Pixel, "main");
            };
            if (screenCache && !world_shadow_pages_) {
                world_light_shader_ = loadWorldShader("Forward/DeferredLighting_world_screen");
                screenCache = world_light_shader_ != handles::INVALID_SHADER;
            } else if (screenCache) {
                world_light_shader_ = loadWorldShader(screenAudit ? "Forward/DeferredLighting_world_atlas_screen_audit" :
                                                                    "Forward/DeferredLighting_world_atlas_screen");
                screenCache = world_light_shader_ != handles::INVALID_SHADER;
                if (screenCache && !screenAudit && device_->GetPlatform() == RHIPlatform::Vulkan) {
                    world_light_fast_shader_ = loadWorldShader("Forward/DeferredLighting_world_atlas_screen_fast");
                    auto missBytes = SelfLoadShaderSource("Forward/DeferredLighting_miss.comp",
                                                          device_->GetPlatform(), ShaderStage::Compute, "");
                    if (!missBytes.empty()) {
                        world_light_miss_cs_ = device_->CreateShader(
                            missBytes.data(), missBytes.size(), ShaderStage::Compute, "main");
                    }
                }
            }
            if (!screenCache) {
                world_light_shader_ = loadWorldShader(world_shadow_map_ ? "Forward/DeferredLighting_world_shadowmap" :
                    world_shadow_pages_ ? "Forward/DeferredLighting_world_atlas" : "Forward/DeferredLighting_world");
            }
        }
        if (world_light_shader_ == handles::INVALID_SHADER)
            PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] missing deferred world-light shader";
    }
    deferred_module_->Initialize(device_, deferred_vs_, world_lights_enabled_ ? world_light_shader_ : deferred_ps_,
                                 render_width_, render_height_, world_lights_enabled_, world_shadow_pages_ != 0,
                                 screenCache, screenCache && screenAudit);
    if (screenCache && !screenAudit &&
        world_light_fast_shader_ != handles::INVALID_SHADER &&
        world_light_miss_cs_ != handles::INVALID_SHADER) {
        deferred_module_->SetScreenSunFastShaders(world_light_fast_shader_, world_light_miss_cs_);
    }
    // T4.6.5 part 37: forward cached IBL handles (if SetIBLResources was
    // called before SetLumenConfig).
    deferred_module_->SetIBLResources(ibl_irradiance_, ibl_prefilter_, ibl_brdf_lut_);

    if(EnvironmentVisibilityRequested(device_)) {
        environment_visibility_module_=std::make_unique<EnvironmentVisibilityModule>();
        environment_geometry_digest_=0;
        // 平台参数取设备实平台：Vulkan 读 spv、D3D12 读 .cso 镜像（入口均
        // 为 "main"——该 spv 的 OpEntryPoint 就是 main，cso 由包装统一为 main）。
        const bool nativeMetal=device_->GetPlatform()==RHIPlatform::Metal;
        auto traceCode=SelfLoadShaderSource(nativeMetal?"EnvironmentVisibility.metal":"Lumen/EnvironmentVisibility_trace.comp",device_->GetPlatform(),ShaderStage::Compute,nativeMetal?"Lumen/":"");
        auto resolveCode=nativeMetal?traceCode:SelfLoadShaderSource("Lumen/EnvironmentVisibility_resolve.comp",device_->GetPlatform(),ShaderStage::Compute,"");
        if(nativeMetal && !resolveCode.empty()) {
            const std::string define="#define ENV_VIS_RESOLVE 1\n";
            resolveCode.insert(resolveCode.begin(),define.begin(),define.end());
        }
        ShaderHandle trace=traceCode.empty()?handles::INVALID_SHADER:device_->CreateShader(traceCode.data(),traceCode.size(),ShaderStage::Compute,nativeMetal?"environment_visibility_trace":"main");
        ShaderHandle resolve=resolveCode.empty()?handles::INVALID_SHADER:device_->CreateShader(resolveCode.data(),resolveCode.size(),ShaderStage::Compute,nativeMetal?"environment_visibility_resolve":"main");
        // 目标网格按逻辑视口派生（logical 未就绪时退回渲染分辨率）。
        const u32 logicalW = logical_width_ ? logical_width_ : render_width_;
        const u32 logicalH = logical_height_ ? logical_height_ : render_height_;
        const u32 visibilityDivisor = EnvironmentVisibilityTargetDivisor();
        const u32 visibilityW = std::max(1u, logicalW / visibilityDivisor);
        const u32 visibilityH = std::max(1u, logicalH / visibilityDivisor);
        if(!environment_visibility_module_->Initialize(device_,trace,resolve,render_width_,render_height_,visibilityW,visibilityH))
            PRIMAL_LOG_STREAM(Error,"Render") << "[EnvironmentVisibility] unavailable; environment contribution remains unsupported";
        else
            PRIMAL_LOG_STREAM(Info,"Render") << "[EnvironmentVisibility] source=" << render_width_ << "x" << render_height_
                << " target=" << visibilityW << "x" << visibilityH
                << " trace=" << (visibilityW+1)/2 << "x" << (visibilityH+1)/2
                << " divisor=" << visibilityDivisor << " policy=logical_viewport_derived";
        if(const char* audit=std::getenv("PRIMAL_PAIR_FRAME_AUDIT");audit && std::strcmp(audit,"1")==0 && trace!=handles::INVALID_SHADER){u64 hash=14695981039346656037ull;for(u8 byte:traceCode){hash^=byte;hash*=1099511628211ull;}environment_visibility_module_->SetFrameAuditTraceHash(hash);}
        environment_visibility_shaders_[0]=trace;environment_visibility_shaders_[1]=resolve;
    }

    final_blit_module_ = std::make_unique<FinalBlitModule>();
    final_blit_module_->Initialize(device_, blit_vs_, blit_ps_);

    // runtime-ui S1：FinalBlit 之后的 UI 叠绘（CPU 栅格 + Metal GPU alpha blit）。
    ui_overlay_module_ = std::make_unique<UiOverlayModule>();
    const auto uiPlatform = device_->GetPlatform();
    std::vector<u8> uiPixelShader;
    if (uiPlatform == rhi::RHIPlatform::Vulkan || uiPlatform == rhi::RHIPlatform::D3D12)
        uiPixelShader = SelfLoadShaderSource("Forward/UiOverlay", uiPlatform, ShaderStage::Pixel, nullptr);
    if (!ui_overlay_module_->Initialize(device_, blit_vs_, uiPixelShader)) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[StandardPipeline] UiOverlay module init failed — UI overlay disabled" << std::endl;
        ui_overlay_module_.reset();
    }

    // Pass Debug View：着色器自加载（编辑器路径无 SetShaderHandles 引导），
    // 加载失败软降级——debug 视图整体禁用，正常出图不受影响。
    // iOS：直接跳过——其 Metal 字节码仍走桌面 dev 绝对路径（PassDebugViewModule
    // LoadPassDebugBytecode），真机缺文件、模拟器读 Mac 文件触发 TCC 阻塞；
    // debug 视图不在 M1 验收面，blob 化后再按能力启用。
#if defined(PRIMAL_IOS)
    pass_debug_view_module_ = nullptr;
#else
    pass_debug_view_module_ = std::make_unique<PassDebugViewModule>();
    if (!pass_debug_view_module_->Initialize(device_)) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[StandardPipeline] PassDebugView module unavailable — pass debug views disabled" << std::endl;
        pass_debug_view_module_.reset();
    }
#endif

    // PRIMAL_PASS_DEBUG=<name>（off/albedo/normal/.../sc_atlas）：headless 测试
    // 与复现用启动旋钮（UI/CLI 走 PipelineSetPassDebugView）。未知名告警忽略。
    if (const char* e = std::getenv("PRIMAL_PASS_DEBUG")) {
        const s32 v = ParsePassDebugViewName(e);
        if (v > 0) {
            SetPassDebugView(static_cast<u32>(v));
        } else if (v < 0) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[StandardPipeline] PRIMAL_PASS_DEBUG='" << e << "' is not a valid view name" << std::endl;
        }
    }

    // SDF visualization module (toggled at runtime via SetSDFVisualization).
    // Reuses the fullscreen triangle vertex shader (blit_vs_).
    if (sdf_viz_ps_ != handles::INVALID_SHADER) {
        sdf_viz_module_ = std::make_unique<SDFVisualizationModule>();
        sdf_viz_module_->Initialize(device_, blit_vs_, sdf_viz_ps_);
    }

    // M0 神经渲染 debug 链路：PRIMAL_NEURAL_DEBUG=1 时激活。模块自加载
    // shader 字节码与 .pnn 权重资产；env 未设置时零资源零开销。
    if (const char* nd = std::getenv("PRIMAL_NEURAL_DEBUG"); nd && nd[0] == '1') {
        auto module = std::make_unique<NeuralDebugModule>();
        if (module->Initialize(device_, render_width_, render_height_)) {
            neural_debug_module_ = std::move(module);
            neural_debug_enabled_ = true;
        }
    }

    // M1 神经降噪训练数据采集：PRIMAL_NEURAL_CAPTURE=1 时激活（自加载，
    // take 完成后自动 idle）。
    if (const char* nc = std::getenv("PRIMAL_NEURAL_CAPTURE"); nc && nc[0] == '1') {
        auto module = std::make_unique<NeuralCaptureModule>();
        if (module->Initialize(device_, render_width_, render_height_)) {
            neural_capture_module_ = std::move(module);
        }
    }

    // M1 神经降噪推理：PRIMAL_NEURAL_DENOISE=1 时激活（自加载，纯推理）。
    if (const char* ndn = std::getenv("PRIMAL_NEURAL_DENOISE"); ndn && ndn[0] == '1') {
        auto module = std::make_unique<NeuralDenoiseModule>();
        if (module->Initialize(device_, render_width_, render_height_)) {
            neural_denoise_module_ = std::move(module);
        }
    }

    // R2.1 神经帧生成：PRIMAL_FRAMEGEN=1 时激活（shim 自加载；shim 内部走
    // MLX/Metal，但数据面是 CPU 缓冲，引擎两个后端均可用）。
    if (const char* fg = std::getenv("PRIMAL_FRAMEGEN"); fg && fg[0] == '1') {
        auto module = std::make_unique<NeuralFrameGenModule>();
        if (module->Initialize(device_, render_width_, render_height_)) {
            neural_framegen_module_ = std::move(module);
            const char* fp = std::getenv("PRIMAL_FRAMEGEN_PRESENT");
            framegen_present_ = fp && fp[0] == '1';
        }
    }

    // NR transformer 推理：PRIMAL_NEURAL_NR=1 时激活（间隔门控；默认关）。
    if (const char* nr = std::getenv("PRIMAL_NEURAL_NR"); nr && nr[0] == '1') {
        auto module = std::make_unique<NeuralNRModule>();
        if (module->Initialize(device_, render_width_, render_height_)) {
            neural_nr_module_ = std::move(module);
        }
    }

    if (settings_.quality.enable_ddgi && gi_gather_shader_ != handles::INVALID_SHADER) {
        gi_gather_module_ = std::make_unique<GIGatherModule>();
        const auto [gatherBaseW, gatherBaseH, fromRender] =
            GatherDimensions(render_width_, render_height_, logical_width_, logical_height_);
        const bool gatherInitialized = gi_gather_module_->Initialize(
            device_, gi_gather_shader_, gatherBaseW, gatherBaseH,
            glossySourceAuditShader);
        PRIMAL_LOG_STREAM(Info, "Render") << "[DDGI_GATHER_BASE] render=" << render_width_ << "x" << render_height_
            << " gather_base=" << gatherBaseW << "x" << gatherBaseH
            << " mode=" << (fromRender ? "render" : "logical") << std::endl;
        if (!gatherInitialized) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[GIGather] initialization failed; gather path disabled"
                << std::endl;
            gi_gather_module_->Shutdown();
            gi_gather_module_.reset();
        }
    }

    // M8/T8.5: real-mesh DDGI probe sphere overlay (SetProbeSphereDebug /
    // SPGI_PROBE_SPHERES=1 in the Sponza test).
    // B1 L3: probe 球 overlay——句柄未注入时模块自加载字节码（编辑器路径），
    // 测试注入路径不变。
    // iOS：跳过——自加载回退走桌面 dev 绝对路径（同 PassDebugView 理由）。
#if defined(PRIMAL_IOS)
    probe_sphere_module_ = nullptr;
#else
    probe_sphere_module_ = std::make_unique<DebugProbeSphereModule>();
    probe_sphere_module_->Initialize(device_, probe_sphere_vs_, probe_sphere_ps_);
#endif

    // Vulkan also needs the HDR display composite when all GI features are off:
    // its deferred MRT keeps environment reflection separate from direct radiance.
    // D3D12 与 Vulkan 同形（MRT2 deferred → fusion 合成同样必需）。
    if (settings_.quality.enable_ssgi || settings_.quality.enable_ddgi ||
        device_->GetPlatform() == RHIPlatform::Vulkan ||
        device_->GetPlatform() == RHIPlatform::D3D12) {
        fusion_module_ = std::make_unique<FusionCompositeModule>();
        fusion_module_->Initialize(device_, fusion_indirect_ps_, blit_vs_,
                                   fusion_composite_ps_, render_width_, render_height_);
    }

    // Lightmap 独立消费级（2026-10-20 用户定调：开 lightmap ⇒ Lumen GI 完全
    // 关闭，v3 由两渲染站点 lmMutex 门控实现）：模块自装 shader；非
    // Vulkan/Metal 平台或 shader 未部署时 Initialize 返回 false、模块不
    // 存在——渲染图与既有路径零差异。
    if (fusion_module_) {
        lightmap_module_ = std::make_unique<LightmapModule>();
        if (!lightmap_module_->Initialize(device_, blit_vs_, render_width_, render_height_)) {
            lightmap_module_.reset();
        }
    }

    if (settings_.quality.enable_surface_cache && settings_.quality.enable_ddgi) {
        sc_ddgi_module_ = std::make_unique<SCDDGIIntegrationModule>();
        sc_ddgi_module_->Initialize(device_, sc_card_radiance_shader_,
                                    sc_probe_irradiance_shader_, render_width_, render_height_);
    }

    // --- Lumen passes ---
    InitializeLumenPasses();
#endif // !__EMSCRIPTEN__

    // --- Forward renderer (editor mode) ---
    // iOS：不可跳过——PipelineRegisterMeshEntity 以 forward_renderer_ 为前置
    // （2026-11-27 实测：置空后注入实体全部注册失败 → 编辑器路径黑屏）。
    // 其 Metal 着色器从 bundle 相对路径的 .metal 源运行时编译（宿主随包
    // 部署 Engine/Graphics/Metal/shaders 树，ResolveShaderPath 按 exe 目录
    // 命中）；桌面不变。
    forward_renderer_ = std::make_unique<ForwardSceneRenderer>();
    forward_renderer_->Initialize(device_, render_width_, render_height_, DataFormat::BGRA8_UNorm, world_lights_enabled_);
}

void StandardRenderPipeline::ShutdownSubsystems() {
    if(world_sun_cancel_) world_sun_cancel_->store(true,std::memory_order_relaxed);
    world_sun_pending_={};
    world_sun_bounds_.clear();
    world_sun_bounds_digest_=world_sun_bounds_generation_=0;
    world_sun_needs_build_=true;
    if (radiance_zeros_ != handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(radiance_zeros_);
        radiance_zeros_ = handles::INVALID_RESOURCE;
    }
    world_sky_active_ = sky_reset_pending_ = recorded_sky_reset_ = false;
    static_light_cells_={};
    surface_uv_ = {};
    surface_geometry_epoch_ = ~u64(0);
    surface_geometry_table_ = handles::INVALID_RESOURCE;
    for (auto& slot : world_light_slots_) {
        if (slot.table != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.table);
        if (slot.sun_info != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.sun_info);
        if (slot.metal_meta != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.metal_meta);
        if (slot.surface_geometry != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.surface_geometry);
        if (slot.candidates != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.candidates);
        slot = {};
    }
    world_bounce_reference_.Shutdown(*device_);
    world_shadow_atlas_.Shutdown(*device_);
    world_light_records_.clear();
    if (world_light_shader_ != handles::INVALID_SHADER) {
        device_->DestroyShader(world_light_shader_);
        world_light_shader_ = handles::INVALID_SHADER;
    }
    if (world_light_fast_shader_ != handles::INVALID_SHADER) {
        device_->DestroyShader(world_light_fast_shader_);
        world_light_fast_shader_ = handles::INVALID_SHADER;
    }
    if (world_light_miss_cs_ != handles::INVALID_SHADER) {
        device_->DestroyShader(world_light_miss_cs_);
        world_light_miss_cs_ = handles::INVALID_SHADER;
    }
    // GPUMesher shutdown before device goes away.
    pcg::GPUMesher::Get().Shutdown();

    // GlobalSDF holds a data_provider_ whose destructor issues device_->Destroy*
    // calls. Reset it here while device_ is still alive — the singleton's own
    // destructor runs at program exit, after the RHI device is gone, so leaving
    // the provider alive causes a use-after-free in AnalyticSDFProvider::~.
    nanite::GlobalSDF::Get().Shutdown();

    if (pcg_sdf_readback_initialized_) { pcg_sdf_readback_.Shutdown(); pcg_sdf_readback_initialized_ = false; }

    if (sc_ddgi_module_) { sc_ddgi_module_->Shutdown(); sc_ddgi_module_.reset(); }
    if (lightmap_module_) { lightmap_module_->Shutdown(); lightmap_module_.reset(); }
    if (fusion_module_) { fusion_module_->Shutdown(); fusion_module_.reset(); }
    if (gi_gather_module_) { gi_gather_module_->Shutdown(); gi_gather_module_.reset(); }
    if (final_blit_module_) { final_blit_module_->Shutdown(); final_blit_module_.reset(); }
    if (ui_overlay_module_) { ui_overlay_module_->Shutdown(); ui_overlay_module_.reset(); }
    if (pass_debug_view_module_) { pass_debug_view_module_->Shutdown(); pass_debug_view_module_.reset(); }
    if (sdf_viz_module_) { sdf_viz_module_->Shutdown(); sdf_viz_module_.reset(); }
    if (neural_debug_module_) { neural_debug_module_->Shutdown(); neural_debug_module_.reset(); }
    if (neural_capture_module_) { neural_capture_module_->Shutdown(); neural_capture_module_.reset(); }
    if (neural_denoise_module_) { neural_denoise_module_->Shutdown(); neural_denoise_module_.reset(); }
    if (neural_framegen_module_) { neural_framegen_module_->Shutdown(); neural_framegen_module_.reset(); }
    if (neural_nr_module_) { neural_nr_module_->Shutdown(); neural_nr_module_.reset(); }
    framegen_present_ = false;
    if (probe_sphere_module_) { probe_sphere_module_->Shutdown(); probe_sphere_module_.reset(); }
    if(environment_visibility_module_) {environment_visibility_module_->Shutdown();environment_visibility_module_.reset();environment_geometry_digest_=0;}
    for(auto& shader:environment_visibility_shaders_) if(shader!=handles::INVALID_SHADER) {device_->DestroyShader(shader);shader=handles::INVALID_SHADER;}
    if (deferred_module_) { deferred_module_->Shutdown(); deferred_module_.reset(); }
    if (shadow_module_) { shadow_module_->Shutdown(); shadow_module_.reset(); }
    if (reflection_module_) { reflection_module_->Shutdown(); reflection_module_.reset(); }

    // Forward renderer (editor mode)
    if (forward_renderer_) { forward_renderer_->Shutdown(); forward_renderer_.reset(); }
    animation::shutdown_skinning_pass(device_);

    if (scene_snapshot_) { scene_snapshot_->Shutdown(); scene_snapshot_.reset(); }
    if (color_history_) { color_history_->Shutdown(); color_history_.reset(); }
    if (depth_history_) { depth_history_->Shutdown(); depth_history_.reset(); }
    if (hzb_system_) { hzb_system_->Shutdown(); hzb_system_.reset(); }
    nanite::GPUDrivenDrawPipeline::Get().SetDagStreamingManager(nullptr);
    delete streaming_manager_;
    streaming_manager_ = nullptr;

    // Shutdown singletons (must happen before device shutdown)
    if (culling_pipeline_) { culling_pipeline_->Shutdown(); culling_pipeline_ = nullptr; }
    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
    if (gpuDraw.IsInitialized()) { gpuDraw.Shutdown(); }

    subsystems_initialized_ = false;
}

void StandardRenderPipeline::RegisterDebugLightmap() {
    if (!lightmap_module_) return;
    lightmap_module_->RegisterDebugLightmap();
}

void StandardRenderPipeline::AddLightmapBakeMeshOverride(id::id_type mesh_content_id,
                                                          const math::m4x4& transform) {
    lightmapBakeOverrides_.push_back({mesh_content_id, transform});
}

void StandardRenderPipeline::SetLightmapBakeAlbedoTexture(id::id_type mesh_content_id,
                                                          const u8* srgb_rgb, u32 w, u32 h) {
    if (!srgb_rgb || w == 0 || h == 0) {
        lightmapBakeAlbedoTex_.erase(mesh_content_id);
        lightmapBakeAlbedoDims_.erase(mesh_content_id);
        return;
    }
    lightmapBakeAlbedoTex_[mesh_content_id].assign(
        srgb_rgb, srgb_rgb + (size_t)w * h * 3);
    lightmapBakeAlbedoDims_[mesh_content_id] = {w, h};
}

bool StandardRenderPipeline::RegisterLightmapEntityDirect(id::id_type mesh_content_id,
                                                          u32 entity_id,
                                                          const float scale_bias[4]) {
    if (!lightmap_module_) return false;
    return lightmap_module_->RegisterEntityDirect(mesh_content_id, entity_id, scale_bias);
}

bool StandardRenderPipeline::SetLightmapPage(const std::string& path) {
    if (!lightmap_module_) return false;
    return lightmap_module_->LoadLightmap(path);
}

void StandardRenderPipeline::ClearLightmapPage() {
    if (lightmap_module_) lightmap_module_->ClearLightmap();
}

// 异步烘焙（2026-10-29 无响应修复轮）共用装配：场景收集 + §14 per-mesh
// 贴图 albedo 挂接 + 覆写网格并入。主线程调用（读 RenderScene 代理与
// 管道旁路登记——装配即快照，返回后 collected 自持有全部存储）。
bool StandardRenderPipeline::PrepareBakeScene(baking::CollectedBakeScene& collected,
                                              std::string& err) {
    const RenderScene* scene = current_scene_ ? current_scene_ : &default_scene_;
    if (!scene) {
        err = "no active scene";
        return false;
    }
    if (!baking::CollectBakeScene(*scene, collected, err)) {
        err = "collect: " + err;
        return false;
    }
    // §14 方案 B：per-mesh 贴图 albedo 挂接（source_mesh_id 键控；收集器已
    // 提取材质 UV0）。挂上的网格栅格化走逐 texel 双线性采样，其余回退
    // per-mesh 平均（方案 A）。
    if (!lightmapBakeAlbedoTex_.empty()) {
        u32 hooked = 0;
        for (auto& m : collected.scene.meshes) {
            const auto it = lightmapBakeAlbedoTex_.find(m.source_mesh_id);
            if (it == lightmapBakeAlbedoTex_.end() || !m.material_uvs) continue;
            const auto dit = lightmapBakeAlbedoDims_.find(m.source_mesh_id);
            if (dit == lightmapBakeAlbedoDims_.end()) continue;
            m.albedo_texture = it->second.data();
            m.albedo_tex_w = dit->second.first;
            m.albedo_tex_h = dit->second.second;
            ++hooked;
        }
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[Lightmap] per-texel albedo textures hooked: " << hooked
            << "/" << collected.scene.meshes.size() << " meshes";
    }
    // 测试/工具覆写网格并入（世界坐标直拷；见 AddLightmapBakeMeshOverride 注）。
    for (const auto& ov : lightmapBakeOverrides_) {
        rhi::RHIMeshAsset asset;
        if (!content::get_rhi_mesh_asset(content::get_rhi_mesh_id(ov.first), asset)) continue;
        if (asset.lightmap_uv_buffer.size() < (size_t)asset.num_vertices * 8) continue;
        baking::BakeMesh m{};
        // 恒等变换下的世界拷贝（覆写路径约定：资产即世界坐标）。
        const auto* src = reinterpret_cast<const float*>(asset.position_buffer.data());
        auto& pos = collected.ownedPositions.emplace_back();
        pos.resize((size_t)asset.num_vertices * 3);
        for (u32 v = 0; v < asset.num_vertices; ++v) {
            pos[v * 3 + 0] = src[v * 3 + 0] * math::elem(ov.second, 0, 0) +
                             src[v * 3 + 1] * math::elem(ov.second, 1, 0) +
                             src[v * 3 + 2] * math::elem(ov.second, 2, 0) +
                             math::elem(ov.second, 3, 0);
            pos[v * 3 + 1] = src[v * 3 + 0] * math::elem(ov.second, 0, 1) +
                             src[v * 3 + 1] * math::elem(ov.second, 1, 1) +
                             src[v * 3 + 2] * math::elem(ov.second, 2, 1) +
                             math::elem(ov.second, 3, 1);
            pos[v * 3 + 2] = src[v * 3 + 0] * math::elem(ov.second, 0, 2) +
                             src[v * 3 + 1] * math::elem(ov.second, 1, 2) +
                             src[v * 3 + 2] * math::elem(ov.second, 2, 2) +
                             math::elem(ov.second, 3, 2);
        }
        auto& uv = collected.ownedUvs.emplace_back();
        uv.assign(reinterpret_cast<const float*>(asset.lightmap_uv_buffer.data()),
                  reinterpret_cast<const float*>(asset.lightmap_uv_buffer.data()) +
                      (size_t)asset.num_vertices * 2);
        auto& idx = collected.ownedIndices.emplace_back();
        idx.resize(asset.num_indices);
        if (asset.index_size == 4) {
            std::memcpy(idx.data(), asset.index_buffer.data(),
                        (size_t)asset.num_indices * 4);
        } else {
            const auto* src16 = reinterpret_cast<const u16*>(asset.index_buffer.data());
            for (u32 i = 0; i < asset.num_indices; ++i) idx[i] = src16[i];
        }
        m.positions = pos.data();
        m.lightmap_uvs = uv.data();
        m.indices = idx.data();
        m.vertex_count = asset.num_vertices;
        m.index_count = asset.num_indices;
        m.name = "mesh_" + std::to_string(ov.first) + "_e700";
        collected.scene.meshes.push_back(m);
    }
    return true;
}

bool StandardRenderPipeline::LightmapExclusive() const {
    return lightmap_module_ && lightmap_module_->IsActive() && !std::getenv("PRIMAL_LIGHTMAP_COEXIST");
}

// Consume the worker's published path on the render thread, before preflight.
void StandardRenderPipeline::ConsumePendingLightmapLoad() {
    if (pendingAsyncLightmapLoad_.exchange(false, std::memory_order_acq_rel)) {
        if (lightmap_module_ && lightmap_module_->LoadLightmap(pendingAsyncLightmapPath_)) {
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[Lightmap][async] page loaded on main thread: "
                << pendingAsyncLightmapPath_ << std::endl;
        } else {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[Lightmap][async] main-thread LoadLightmap FAILED: "
                << pendingAsyncLightmapPath_ << std::endl;
        }
    }
}

bool StandardRenderPipeline::BakeSceneLightmapsAsync(const baking::LightmapBakeSettings& settings,
                                                     const std::vector<float>& density_ladder,
                                                     baking::LightmapProgressCallback progress,
                                                     void* progress_user) {
    if (asyncBakeRunning_.exchange(true, std::memory_order_acq_rel)) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[Lightmap][async] bake already running — request ignored" << std::endl;
        return false;  // exchange 已再置 true，语义不变（仍有 worker 在跑）
    }
    if (!lightmap_module_) {
        asyncBakeRunning_.store(false, std::memory_order_release);
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[Lightmap][async] module unavailable (non-Vulkan or spv missing)" << std::endl;
        return false;
    }
    // 主线程装配快照（秒级）——worker 只做纯 CPU 烘焙。
    auto collected = std::make_shared<baking::CollectedBakeScene>();
    std::string err;
    if (!PrepareBakeScene(*collected, err)) {
        asyncBakeRunning_.store(false, std::memory_order_release);
        PRIMAL_LOG_STREAM(Error, "Render") << "[Lightmap][async] " << err << std::endl;
        return false;
    }
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[Lightmap][async] bake started on worker thread (atlas "
        << settings.atlas_size << ", spp " << settings.samples_per_texel
        << ", window stays responsive)" << std::endl;
    std::thread([this, collected, settings, density_ladder, progress, progress_user]() {
        std::vector<float> ladder = density_ladder.empty()
            ? std::vector<float>{settings.texel_density} : density_ladder;
        baking::LightmapBakeResult r{};
        for (float density : ladder) {
            baking::LightmapBakeSettings s = settings;
            s.texel_density = density;
            r = baking::BakeLightmaps(collected->scene, s, progress, progress_user);
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[Lightmap][async] density=" << density << " -> "
                << (r.ok ? "OK" : r.error) << std::endl;
            if (r.ok) break;
        }
        if (r.ok) {
            pendingAsyncLightmapPath_ = r.output_path;  // 先写路径再 release 置位
            pendingAsyncLightmapLoad_.store(true, std::memory_order_release);
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[Lightmap][async] baked -> " << r.output_path
                << " (" << r.entries.size() << " entries, " << r.atlas_width
                << "x" << r.atlas_height << ") — awaiting main-thread load" << std::endl;
        } else {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[Lightmap][async] all densities failed, last: " << r.error << std::endl;
        }
        asyncBakeRunning_.store(false, std::memory_order_release);
    }).detach();
    return true;
}

bool StandardRenderPipeline::BakeSceneLightmaps(const baking::LightmapBakeSettings& settings,
                                                std::string* out_path, std::string* out_err,
                                                std::vector<baking::LightmapMeshEntry>* out_entries,
                                                baking::LightmapProgressCallback progress,
                                                void* progress_user) {
    if (!lightmap_module_) {
        if (out_err) *out_err = "lightmap module unavailable (non-Vulkan or spv missing)";
        return false;
    }
    baking::CollectedBakeScene collected;
    std::string err;
    if (!PrepareBakeScene(collected, err)) {
        if (out_err) *out_err = err;
        return false;
    }

    const baking::LightmapBakeResult r =
        baking::BakeLightmaps(collected.scene, settings, progress, progress_user);
    if (!r.ok) {
        if (out_err) *out_err = "bake: " + r.error;
        return false;
    }
    if (!lightmap_module_->LoadLightmap(r.output_path)) {
        if (out_err) *out_err = "load: " + r.output_path;
        return false;
    }
    if (out_path) *out_path = r.output_path;
    if (out_entries) *out_entries = r.entries;
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[Lightmap] scene baked -> " << r.output_path << " (" << r.entries.size()
        << " entries, " << r.atlas_width << "x" << r.atlas_height << ")" << std::endl;
    return true;
}

// ============================================================================
// Lumen Pass Init / Shutdown
// ============================================================================

void StandardRenderPipeline::InitializeDDGIVolumes() {
    if (!device_) return;
    const auto& config = settings_.lumen;

    // Scene-fit probe grid (Docs/completed/2026-09-18-ddgi-scene-fit-probe-grid-plan.md
    // §5.4): when ddgi_fit_to_bounds, the near volume's counts are derived
    // from the coverage box (ceil(extent/spacing)+1 per axis, clamp 4..64)
    // and probe[0] sits on the box's min corner. Pure arithmetic, shared with
    // the unit tests via DDGIFitGrid.h.
    const bool autoFit = config.ddgi_fit_bounds_auto && !has_offline_sdf_;
    const bool ddgiFit = config.ddgi_fit_to_bounds && (!autoFit || ddgi_fit_has_latched_);
    const float nearSpacing = ddgiFit && autoFit ? ddgi_fit_latched_spacing_ : config.ddgi_probe_spacing;
    const lumen::DDGIFitGrid fitGrid = ddgiFit
        ? lumen::DDGIFitGridFromBounds(config.ddgi_fit_bounds_min,
                                       config.ddgi_fit_bounds_max,
                                       nearSpacing,
                                       config.ddgi_fit_margin)
        : lumen::DDGIFitGrid{};

    // T4.1: capture the base GI budgets before the governor starts scaling them.
    const u32 nearCountX = ddgiFit ? fitGrid.count_x : config.ddgi_probe_count_x;
    const u32 nearCountY = ddgiFit ? fitGrid.count_y : config.ddgi_probe_count_y;
    const u32 nearCountZ = ddgiFit ? fitGrid.count_z : config.ddgi_probe_count_z;
    gi_base_probe_budget_ = std::min(nearCountX * nearCountY * nearCountZ, gi_profile_.max_probes_per_frame);

    // DDGI — T5.5 multi-volume runtime (cap 4, config-driven).
    if (settings_.quality.enable_ddgi) {
        // Volume list: explicit overrides win; else derive near + far (T4.4).
        std::vector<lumen::LumenVolumeConfig> vols = config.volume_overrides;
        if (vols.empty()) {
            const u32 rays = lumen::DerivedDDGIRaysPerProbe(device_->GetPlatform(), config);
            vols.push_back(lumen::LumenVolumeConfig{});   // near defaults filled below
            if (config.ddgi_enable_far_volume) {
                // R4: 局部变量改名 farVol——Windows 侧 rpcndr.h 把 near/far 定义为
                // 空宏（`far.xxx` → `.xxx` C2059、`push_back(far)` → 0 实参 C2661）。
                lumen::LumenVolumeConfig farVol{};
                farVol.probe_count_x = config.ddgi_far_probe_count_x;
                farVol.probe_count_y = config.ddgi_far_probe_count_y;
                farVol.probe_count_z = config.ddgi_far_probe_count_z;
                farVol.probe_spacing = config.ddgi_far_probe_spacing;
                farVol.rays_per_probe = rays;
                farVol.ray_max_distance = config.ddgi_far_ray_max_distance;
                farVol.update_budget_divisor = 4;
                vols.push_back(farVol);
            }
            if (ddgiFit) {
                // Scene-fit near volume: fitted counts + min-corner origin
                // (RTXGI (N-1)×S coverage convention). The origin rides the
                // runtime params — LumenVolumeConfig::origin_override stays
                // reserved for static bakes / gizmo editing (plan §5.1).
                vols[0].probe_count_x = fitGrid.count_x;
                vols[0].probe_count_y = fitGrid.count_y;
                vols[0].probe_count_z = fitGrid.count_z;
            } else {
                vols[0].probe_count_x = config.ddgi_probe_count_x;
                vols[0].probe_count_y = config.ddgi_probe_count_y;
                vols[0].probe_count_z = config.ddgi_probe_count_z;
            }
            vols[0].rays_per_probe = rays;
            vols[0].probe_spacing = nearSpacing;
            vols[0].ray_max_distance = config.ddgi_ray_max_distance;
        }
        if (vols.size() > 4) vols.resize(4);

        static const char* kPrefixes[4] = {"", "Far", "Vol2", "Vol3"};
        for (u32 vi = 0; vi < vols.size(); ++vi) {
            const auto& vc = vols[vi];
            lumen::DDGIRuntimeParams vp{};
            vp.use_surface_transport = lumen::UseSurfaceTransport(device_->GetPlatform(), config);
            vp.sync_depth_history = config.ddgi_sync_depth_history;
            vp.probe_count_x = vc.probe_count_x;
            vp.probe_count_y = vc.probe_count_y;
            vp.probe_count_z = vc.probe_count_z;
            vp.rays_per_probe = vc.rays_per_probe;
            vp.probe_spacing = vc.probe_spacing;
            vp.irradiance_temporal_weight = config.ddgi_irradiance_temporal_weight;
            vp.depth_temporal_weight = config.ddgi_depth_temporal_weight;
            vp.ray_max_distance = vc.ray_max_distance;
            if (ddgiFit && vi == 0) {
                vp.probe_origin = fitGrid.origin;
                vp.use_probe_origin = true;
            }
            if (vi > 0 && vc.update_budget_divisor > 1)
                vp.max_probes_per_frame = 16384u / vc.update_budget_divisor;
            // Explicit Vulkan experiment: reference and candidate share lifecycle.
            const char* farBudgetEnv=std::getenv("PRIMAL_DDGI_FAR_UPDATE_BUDGET");
            const char* normalCacheEnv=std::getenv("PRIMAL_DDGI_INSTANCE_NORMAL_CACHE");
            const bool farExperiment=device_->GetPlatform()==RHIPlatform::Vulkan &&
                farBudgetEnv && (std::strcmp(farBudgetEnv,"512")==0 || std::strcmp(farBudgetEnv,"2048")==0) &&
                vp.rays_per_probe==128 && !(normalCacheEnv && std::strcmp(normalCacheEnv,"1")==0);
            vp.deferred_field_reset=farExperiment;
            const char* seed = std::getenv("PRIMAL_DDGI_SEED_FIRST_BOUNCE");
            if (vi == 0 && !farExperiment && seed) {
                if (std::strcmp(seed, "1") == 0) vp.seed_bounce_count = 1;
                else if (std::strcmp(seed, "3") == 0 &&
                         (device_->GetPlatform() == RHIPlatform::Metal || device_->GetPlatform() == RHIPlatform::Vulkan))
                    vp.seed_bounce_count = 3;
            }
            if (vi>0 && farExperiment) {
                vp.far_update_budget=static_cast<u32>(std::strtoul(farBudgetEnv,nullptr,10));
                vp.max_probes_per_frame=vp.far_update_budget;
            }
            if (farBudgetEnv) PRIMAL_LOG_STREAM(Info,"Render") << "[DDGI_FAR_POLICY] volume=" << vi
                << " enabled=" << (farExperiment && vi>0) << " budget=" << vp.far_update_budget
                << " deferred_reset=" << vp.deferred_field_reset << " rays=" << vp.rays_per_probe
                << " measured_far_gather_supported=0" << std::endl;
            auto vol = std::make_unique<lumen::LumenDDGIPass>();
            if (!vol->Initialize(device_, vp)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[Lumen] DDGI volume " << vi << " init failed" << std::endl;
                // Never promote a far field to the near measured source.
                if (vi == 0 && lumen::UseSurfaceTransport(device_->GetPlatform(), settings_.lumen)) break;
                continue;
            }
            vol->SetDynamicMode(true);   // Mode 11: runtime SDF trace
            if (vi > 0) vol->SetRGNamePrefix(kPrefixes[vi]);
            // 能量所有权 Phase 4b: 远场 ×0.5 退场（审计 §2.5——×0.5 不物理，
            // 是"远场只表达低频"的代理；远场天空改由解析天空路径统一供给，
            // 即 finalize 逃逸分支的 EvaluateSkyBase×SkyColor 单一事实源）。
            // env PRIMAL_GI_FAR_SKY 保留 A/B（=0.5 回到旧档）。
            if (vi > 0) {
                float farSky = 1.0f;
                if (const char* e = std::getenv("PRIMAL_GI_FAR_SKY")) {
                    const float v = (float)std::atof(e);
                    if (v > 0.0f && v <= 1.0f) farSky = v;
                }
                vol->SetFarSkyScale(farSky);
            }
            {
                // GI 根治 Phase 4: 有符号粗场旗标（PRIMAL_DDGI_UNSIGNED_TRACE=1 回滚）。
                bool signedField = offline_sdf_signed_;
                if (const char* e = std::getenv("PRIMAL_DDGI_UNSIGNED_TRACE")) {
                    if (e[0] != '0') signedField = false;
                }
                vol->SetCoarseSdfSigned(signedField);
            }
            ddgi_volumes_[ddgi_volume_count_++] = std::move(vol);
            PRIMAL_LOG_STREAM(Info, "Render") << "[Lumen] DDGI volume " << vi << " initialized ("
                      << vp.probe_count_x << "x" << vp.probe_count_y
                      << "x" << vp.probe_count_z << " @ spacing "
                      << vp.probe_spacing << ")" << std::endl;
        }
        if (ddgiFit && ddgi_volume_count_ > 0) {
            const math::v3 fmax{fitGrid.origin.x + fitGrid.covered.x,
                                fitGrid.origin.y + fitGrid.covered.y,
                                fitGrid.origin.z + fitGrid.covered.z};
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[Lumen] DDGI scene-fit grid: fit_min (" << fitGrid.origin.x << ", "
                << fitGrid.origin.y << ", " << fitGrid.origin.z << ") covered "
                << fitGrid.covered.x << "x" << fitGrid.covered.y << "x" << fitGrid.covered.z
                << " (fit_max " << fmax.x << ", " << fmax.y << ", " << fmax.z << "), margin "
                << config.ddgi_fit_margin << ", probes "
                << fitGrid.count_x * fitGrid.count_y * fitGrid.count_z << std::endl;
        }
    }

    // Re-apply the offline SDF source to the (possibly rebuilt) near volume.
    // SetLumenConfig → ApplyConfigChanges tears down and recreates the DDGI
    // passes; without this the offline source set by the host during pipeline
    // Initialize dies with the old instance and the trace silently falls back
    // to the coarse runtime GlobalSDF.
    if (ddgi_pass_ && offline_sdf_texture_ != handles::INVALID_RESOURCE) {
        ddgi_pass_->SetOfflineSDFSource(offline_sdf_texture_, offline_sdf_origin_,
                                        offline_sdf_extent_, offline_sdf_resolution_);
        ddgi_pass_->SetCoarseSdfSigned(offline_sdf_signed_);   // GI 根治 Phase 4
        ddgi_pass_->SetOfflineHitEvidence(offline_sdf_hit_evidence_);
        PRIMAL_LOG_STREAM(Error, "Render") << "[Lumen] Offline SDF re-applied to DDGI trace ("
                  << offline_sdf_resolution_ << "³)" << std::endl;
    }

    // Placement is a near-volume input only. Other passes retain the runtime GlobalSDF.
    const char* placement = std::getenv("PRIMAL_DDGI_PLACEMENT_SDF");
    const bool placementPath = placement && *placement && std::strcmp(placement, "0") && std::strcmp(placement, "1");
    if (ddgiFit && ddgi_pass_ && ddgi_pass_->UsesMeasuredVisibility() &&
        offline_sdf_texture_ == handles::INVALID_RESOURCE &&
        (!ddgi_placement_override_.empty() || placementPath ||
         lumen::ConfigFlag("PRIMAL_DDGI_PLACEMENT_SDF", config.ddgi_enable_placement_sdf))) {
        const auto result = nanite::ResolvePlacementSdfCachePath(ddgi_placement_override_,
            placementPath ? placement : "", scene_asset_dir_, scene_asset_name_);
        auto field = std::make_shared<nanite::OfflineSDFMerger>();
        if (result.valid_header && field->LoadFromCache(device_, result.resolved_path.c_str()) && field->IsValid()) {
            ddgi_pass_->SetOfflineSDFSource(field->GetTexture(), field->GetOrigin(), field->GetExtent(), field->GetResolution());
            ddgi_pass_->SetCoarseSdfSigned(field->IsSignedEncoding());
            PRIMAL_LOG_STREAM(Info, "Render") << "[DynamicGI] Static probe placement res=" << field->GetResolution()
                << " source=" << result.source << " path=" << result.resolved_path;
            ddgi_placement_field_ = std::move(field);
        } else {
            ddgi_pass_->SetOfflineSDFSource(handles::INVALID_RESOURCE, {}, {}, 0);
            ddgi_pass_->SetCoarseSdfSigned(false);
            PRIMAL_LOG_STREAM(Warn, "Render") << "[DynamicGI] Using runtime GlobalSDF for placement. "
                << result.diagnostic << result.resolved_path;
        }
    }

    if (!ddgi_first_surface_nodes_.empty()) {
        if (ddgi_volume_count_==0) {
            PRIMAL_LOG_STREAM(Error,"Render") << "[DDGI_FIRST_SURFACE] candidate has no active volume";
            std::abort(); // Explicit experiment failure; never silently run the incumbent.
        }
        for (u32 vi=0;vi<ddgi_volume_count_;++vi) {
            if (!ddgi_volumes_[vi] || !ddgi_volumes_[vi]->SetFirstSurfaceGeometry(
                    ddgi_first_surface_nodes_.data(),ddgi_first_surface_nodes_.size(),
                    ddgi_first_surface_triangles_.data(),ddgi_first_surface_triangles_.size())) {
                PRIMAL_LOG_STREAM(Error,"Render") << "[DDGI_FIRST_SURFACE] actual volume setup failed vi=" << vi;
                std::abort(); // Exceptions are disabled in Engine; fail the opt-in experiment.
            }
        }
    }
    if (!ddgi_first_native_triangle_mapping_.empty()) {
        if (ddgi_volume_count_ == 0) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[DDGI_FIRST_NATIVE_NORMAL] candidate has no active volume";
            std::abort();
        }
        const bool sourcesReady =
            ddgi_first_native_positions_ != handles::INVALID_RESOURCE &&
            ddgi_first_native_elements_ != handles::INVALID_RESOURCE &&
            ddgi_first_native_instances_ != handles::INVALID_RESOURCE &&
            ddgi_first_native_materials_ != handles::INVALID_RESOURCE;
        if (sourcesReady) {
            for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
                if (!ddgi_volumes_[vi] ||
                    !ddgi_volumes_[vi]->SetFirstNativeNormalSources(
                        ddgi_first_native_positions_, ddgi_first_native_elements_,
                        ddgi_first_native_instances_, ddgi_first_native_materials_,
                        ddgi_first_native_normal_texture_,
                        ddgi_first_native_normal_sampler_,
                        ddgi_first_native_triangle_mapping_.data(),
                        ddgi_first_native_triangle_mapping_.size())) {
                    PRIMAL_LOG_STREAM(Error, "Render")
                        << "[DDGI_FIRST_NATIVE_NORMAL] actual volume setup failed vi="
                        << vi << std::endl;
                    std::abort();
                }
            }
        } else {
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[DDGI_FIRST_NATIVE_NORMAL] waiting for GPUDrivenDraw geometry buffers"
                << std::endl;
        }
    }
    if (!ddgi_analytic_first_rho_mapping_.empty()) {
        if (!RefreshDDGIAnalyticFirstRhoSources()) {
            std::abort();
        }
    }
}

void StandardRenderPipeline::InitializeLumenPasses() {
    if (!device_) return;
    const auto& config = settings_.lumen;
    gi_profile_ = lumen::GIPlatformProfile::Detect(device_);
    gi_base_page_budget_ = std::min(config.surface_cache_capture_budget, gi_profile_.page_budget);
    gi_governor_ = {};

    // A host registers its meshes after pipeline creation. Only the auto-fit
    // volume depends on the first snapshot. All other passes can start now.
    ddgi_waiting_for_snapshot_ = settings_.quality.enable_ddgi && scene_snapshot_ &&
        config.ddgi_fit_to_bounds && config.ddgi_fit_bounds_auto && !ddgi_fit_has_latched_ &&
        !has_offline_sdf_ && config.volume_overrides.empty();
    if (!ddgi_waiting_for_snapshot_) InitializeDDGIVolumes();

    // ========================================================================
    // [WRC] World Space Radiance Cache（设计文档 §4 Stream A）。
    // [2026-09-20 P4 默认翻转] WRCEnabled() 默认 1（env=0 回退）；High/Ultra
    // 档（或显式 wrc_enable）创建 near + far 两实例。创建门加 Vulkan 平台
    // 守卫——WRC.metal 八件套未移植（parity 后置决策），默认翻转不得把
    // Metal 链推入 shader 缺失路径。独立代码域：创建/接线/销毁全部在本
    // block 内，禁止触碰 DDGI 数据面。
    // ========================================================================
    wrc_volume_count_ = 0;
    const bool wrcPlatformOk = device_ == nullptr ||
        device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
        device_->GetPlatform() == rhi::RHIPlatform::D3D12;
    const bool wrcTierDefault = config.quality == lumen::LumenQualityPreset::High ||
                                config.quality == lumen::LumenQualityPreset::Ultra ||
                                config.quality == lumen::LumenQualityPreset::UltraRT;
    if (wrcPlatformOk && lumen::WRCEnabled() && (config.wrc_enable || wrcTierDefault)) {
        if (!settings_.quality.enable_surface_cache) {
            // 近场命中采样 SC（cache 填充的唯一合法路径）；无 SC 时 WRC 只剩
            // 天空契约，cache 身份不成立——拒绝创建并提示。
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[WRC] Surface Cache disabled — WRC trace would have no SC "
                << "truth layer to cache; WRC not created." << std::endl;
        } else {
            lumen::WRCRuntimeParams nearParams{};
            nearParams.probe_count_x = config.wrc_probe_count_x;
            nearParams.probe_count_y = config.wrc_probe_count_y;
            nearParams.probe_count_z = config.wrc_probe_count_z;
            nearParams.probe_spacing = config.wrc_probe_spacing;
            nearParams.ray_max_distance = config.wrc_ray_max_distance;
            nearParams.update_budget_probes_per_frame = config.wrc_update_budget_probes_per_frame;
            auto nearVol = std::make_unique<lumen::LumenWRCPass>();
            // A5 placement：离线 SDF 已就位时，近场网格从 merger volume 贴合
            //（WRCFitGridFromBounds，probe[0] = fit_min）。SDF 晚于管线创建
            // 到位的场景不做延迟重建（网格容量冻结于 Initialize）——与 DDGI
            // fit+auto 的 settings_dirty_ 重建路径相比是已知收窄，文档记录。
            if (offline_sdf_texture_ != handles::INVALID_RESOURCE && offline_sdf_resolution_ > 0) {
                const math::v3 bmax{ offline_sdf_origin_.x + offline_sdf_extent_.x,
                                     offline_sdf_origin_.y + offline_sdf_extent_.y,
                                     offline_sdf_origin_.z + offline_sdf_extent_.z };
                const lumen::WRCFitGrid wrcFit = lumen::WRCFitGridFromBounds(
                    offline_sdf_origin_, bmax, config.wrc_probe_spacing, 0.0f);
                nearParams.probe_count_x = wrcFit.count_x;
                nearParams.probe_count_y = wrcFit.count_y;
                nearParams.probe_count_z = wrcFit.count_z;
                nearParams.update_budget_probes_per_frame =
                    std::min(nearParams.update_budget_probes_per_frame,
                             wrcFit.count_x * wrcFit.count_y * wrcFit.count_z);
            }
            if (nearVol->Initialize(device_, nearParams)) {
                if (offline_sdf_texture_ != handles::INVALID_RESOURCE && offline_sdf_resolution_ > 0) {
                    const math::v3 bmax{ offline_sdf_origin_.x + offline_sdf_extent_.x,
                                         offline_sdf_origin_.y + offline_sdf_extent_.y,
                                         offline_sdf_origin_.z + offline_sdf_extent_.z };
                    const lumen::WRCFitGrid wrcFit = lumen::WRCFitGridFromBounds(
                        offline_sdf_origin_, bmax, config.wrc_probe_spacing, 0.0f);
                    nearVol->SetVolumeOrigin(wrcFit.origin);
                }
                wrc_volumes_[wrc_volume_count_++] = std::move(nearVol);
            }
            if (config.wrc_enable_far_volume && wrc_volume_count_ > 0) {
                lumen::WRCRuntimeParams farParams{};
                farParams.probe_count_x = config.wrc_far_probe_count_x;
                farParams.probe_count_y = config.wrc_far_probe_count_y;
                farParams.probe_count_z = config.wrc_far_probe_count_z;
                farParams.probe_spacing = config.wrc_far_probe_spacing;
                farParams.ray_max_distance = config.wrc_far_ray_max_distance;
                farParams.update_budget_probes_per_frame =
                    config.wrc_far_probe_count_x * config.wrc_far_probe_count_y * config.wrc_far_probe_count_z;
                auto farVol = std::make_unique<lumen::LumenWRCPass>();
                if (farVol->Initialize(device_, farParams)) {
                    farVol->SetRGNamePrefix("Far");
                    // 远场不采 SC（同 DDGI far 语义：卡片数据是近场真值）。
                    farVol->ClearSurfaceCacheResources();
                    wrc_volumes_[wrc_volume_count_++] = std::move(farVol);
                }
            }
            if (wrc_volume_count_ > 0) {
                PRIMAL_LOG_STREAM(Info, "Render")
                    << "[WRC] enabled: " << wrc_volume_count_ << " volume(s), "
                    << "High/Ultra 世界空间缓存接管 SPGI 远场消费（A3）" << std::endl;
            }
        }
    }
    // 离线 SDF 转发（与 DDGI 同一 host 供给）。
    for (u32 vi = 0; vi < wrc_volume_count_; ++vi) {
        if (wrc_volumes_[vi] && offline_sdf_texture_ != handles::INVALID_RESOURCE) {
            wrc_volumes_[vi]->SetOfflineSDFSource(offline_sdf_texture_, offline_sdf_origin_,
                                                  offline_sdf_extent_, offline_sdf_resolution_);
            wrc_volumes_[vi]->SetCoarseSdfSigned(offline_sdf_signed_);
        }
        if (wrc_volumes_[vi]) {
            wrc_volumes_[vi]->SetPrefilterEnabled(std::getenv("PRIMAL_WRC_PREFILTER") != nullptr);
        }
    }

    // ========================================================================
    // [REFL R4/R5 2026-09-20] 屏幕外 specular 兜底（ReflSpecularTrace）：
    // PRIMAL_REFL=2 启用（v1 仅 SSR+relay；R4 探针档由 PRIMAL_REFL_PROBE=1
    // 叠加）。SC 查询产出率门禁（R1）通过前不建议量产该档——覆盖缺口会
    // 直接成像为反射黑洞。
    // ========================================================================
    refl_specular_pass_.reset();
    if (ReflectionLevel() >= 2u && device_ &&
        device_->GetPlatform() == rhi::RHIPlatform::Vulkan) {
        auto reflPass = std::make_unique<lumen::ReflSpecularTracePass>();
        if (reflPass->Initialize(device_, render_width_, render_height_)) {
            refl_specular_pass_ = std::move(reflPass);
        } else {
            PRIMAL_LOG_STREAM(Warn, "Render")
                << "[REFL] ReflSpecularTrace init failed — running v1 (SSR + relay)" << std::endl;
        }
    }

    // SSAO
    if (settings_.quality.enable_ssao) {
        ssao_pass_ = std::make_unique<lumen::LumenSSAOPass>();
        lumen::SSAOParams ssaoParams{};
        ssaoParams.radius = config.gtao_radius;
        ssaoParams.power = config.gtao_power;
        ssaoParams.direction_count = config.gtao_direction_count;
        ssaoParams.sample_count = config.gtao_sample_count;
        if (!ssao_pass_->Initialize(device_, render_width_, render_height_, ssaoParams)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Lumen] SSAO init failed" << std::endl;
            ssao_pass_.reset();
        }
    }

    // SSGI
    if (settings_.quality.enable_ssgi) {
        ssgi_pass_ = std::make_unique<lumen::LumenSSGIPass>();
        lumen::SSGIParams ssgiParams{};
        ssgiParams.use_surface_transport = lumen::UseSurfaceTransport(device_->GetPlatform(), config);
        ssgiParams.use_history_depth = config.ssgi_use_history_depth;
        ssgiParams.enable_edge_trace = config.ssgi_enable_edge_trace;
        if (!ssgi_pass_->Initialize(device_, render_width_, render_height_, ssgiParams)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Lumen] SSGI init failed" << std::endl;
            ssgi_pass_.reset();
        }
    }

    // Surface Cache — ledger + on-demand switch before Initialize so CreateAtlasTextures
    // records real RHI allocations (P1 step ① legacy path when switch is off).
    if (settings_.quality.enable_surface_cache) {
        surface_cache_pass_ = std::make_unique<lumen::SurfaceCachePass>();
        surface_cache_pass_->SetResourceLedger(&resource_ledger_);
        if (borrowed_light_slots_) surface_cache_pass_->SetLightDispatchSlots(&light_slots_);
        surface_cache_pass_->SetOnDemandAtlasesEnabled(track_resource_submissions_ && p1_candidate_requested_.onDemandSurfaceCache);
        if (!surface_cache_pass_->Initialize(device_, config, world_lights_enabled_, world_shadow_pages_ != 0)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Lumen] Surface Cache init failed" << std::endl;
            surface_cache_pass_.reset();
            if (borrowed_light_slots_) requires_recording_rebuild_ = true;
        } else if (has_offline_sdf_) {
            // A config rebuild creates a new SC pass after the host's SDF
            // setter ran. Rebind the same offline field on SUCCESS; the old
            // failure-only branch silently fell back to coarse GlobalSDF.
            surface_cache_pass_->SetOfflineSDFSource(offline_sdf_texture_,
                offline_sdf_origin_, offline_sdf_extent_, offline_sdf_resolution_, offline_sdf_signed_);
        }
        RefreshCandidateReceipt();
        if (surface_cache_pass_) {
            const auto& scStats = resource_ledger_.GetOwnerStats(rhi::ResourceOwner::SurfaceCache);
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[P1] sc_on_demand requested=" << (p1_candidate_requested_.onDemandSurfaceCache ? 1 : 0)
                << " effective=" << (p1_candidate_effective_.onDemandSurfaceCache ? 1 : 0)
                << " atlas_ledger_live=" << surface_cache_pass_->GetAtlasLedgerLiveCount()
                << " owner_live_handles=" << scStats.liveHandles
                << " owner_live_bytes=" << scStats.liveBytes
                << std::endl;
        }
    }

    // Screen Probes
    // TEMP diagnosis: SPGI_OFF=1 disables the screen-probe chain for A/B
    // isolation of the two-state GI flip.
    if (std::getenv("SPGI_OFF")) {
        settings_.quality.enable_screen_probes = false;
    }
    // TEMP diagnosis: SSGI_OFF=1 disables SSGI the same way.
    if (std::getenv("SSGI_OFF")) {
        settings_.quality.enable_ssgi = false;
    }
    if (settings_.quality.enable_screen_probes) {
        screen_probe_pass_ = std::make_unique<lumen::ScreenProbeGIPass>();
        lumen::ScreenProbeParams probeParams{};
        probeParams.downsample_factor = ScreenProbeSpacing(render_width_, logical_width_, config.screen_probes_spacing);
        probeParams.rays_per_probe = config.screen_probes_rays;
        // T8.13 60FPS: env override — SPGI trace is the top GPU pass (12.6ms);
        // 64→32 rays halves it (F2 importance + spatial filter + denoise
        // absorb the noise; adaptive/bilateral path per M7).
        if (const char* e = std::getenv("SCREEN_PROBE_RAYS")) {
            // 2026-09-17 P1（probe-selection-density-audit §7）：Average 只有
            // 64 lanes、每 lane 读一条——override >64 会只积分前 64 条却按更大
            // raysPerProbe 归一化，能量反而变暗（audit §7 实测警示）。上限钳到
            // 64；更高值需先实现 lane-strided accumulation + 同步归一化。
            u32 requested = std::max(8u, (u32)atoi(e));
            if (requested > 64u) {
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[Lumen] SCREEN_PROBE_RAYS=" << requested
                    << " clamped to 64 — ScreenProbeAverage integrates 64 lanes; "
                       "larger values would dim the result until lane-strided "
                       "accumulation lands" << std::endl;
                requested = 64u;
            }
            probeParams.rays_per_probe = requested;
        }
        probeParams.enable_jitter = config.screen_probes_jitter;   // F5 (M7)
        probeParams.far_cache_start_distance = config.screen_probes_far_cache_start;  // F1 (M7)
        probeParams.enable_importance = config.screen_probes_importance;  // F2 (M7)
        probeParams.adaptive_pos_threshold = config.screen_probes_adaptive_pos_error;  // F4 (M7)
        // 最终防线：config 路径同样钳 64（Average 64-lane 上限，见上）。
        if (probeParams.rays_per_probe > 64u) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[Lumen] screen_probes_rays=" << probeParams.rays_per_probe
                << " clamped to 64 (ScreenProbeAverage 64-lane limit)" << std::endl;
            probeParams.rays_per_probe = 64u;
        }
        // P1（reaudit §4.1/4.2）: 重建后保持诊断模式（测试在 init 前设定）
        screen_probe_pass_->SetTraceDiagMode(spgi_trace_diag_mode_);
        probeParams.near_field_mode = config.screen_probes_near_field_mode;
        probeParams.require_measured_transport = lumen::UseSurfaceTransport(device_->GetPlatform(), config) &&
            (play_diffuse_ == FusionInputs::RequiredDiffuse::ScreenProbeAndDDGI || probeParams.near_field_mode != 0);
        if (probeParams.require_measured_transport)
            PRIMAL_LOG_STREAM(Info, "Render") << "[DynamicGI.SPGI] spacing=" << probeParams.downsample_factor
                << " rays=" << probeParams.rays_per_probe << " jitter=" << probeParams.enable_jitter;
        if (!screen_probe_pass_->Initialize(device_, render_width_, render_height_, probeParams)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Lumen] Screen Probes init failed" << std::endl;
            screen_probe_pass_.reset();
        } else if (offline_sdf_texture_ != handles::INVALID_RESOURCE) {
            // Same rebuild-survival concern as the DDGI forward above: the
            // SDF far-field trace must run on the high-res offline volume.
            screen_probe_pass_->SetOfflineSDFSource(offline_sdf_texture_,
                                                    offline_sdf_origin_,
                                                    offline_sdf_extent_,
                                                    offline_sdf_resolution_);
            PRIMAL_LOG_STREAM(Error, "Render") << "[Lumen] Offline SDF re-applied to SPGI trace ("
                      << offline_sdf_resolution_ << "³)" << std::endl;
        }
    }

    // Static Probe Volume
    static_probe_volume_ = std::make_unique<lumen::StaticProbeVolume>();
    lumen::StaticProbeParams spParams{};
    spParams.grid_dim_x = config.ddgi_probe_count_x;
    spParams.grid_dim_y = config.ddgi_probe_count_y;
    spParams.grid_dim_z = config.ddgi_probe_count_z;
    spParams.spacing = config.ddgi_probe_spacing;
    if (static_probe_volume_->Initialize(device_, spParams)) {
        const char* probeCachePath = "scene.probe_cache";
        if (static_probe_volume_->LoadFromFile(probeCachePath)) {
            static_probe_volume_->UploadToGPU();
            PRIMAL_LOG_STREAM(Info, "Render") << "[Lumen] Loaded static probe cache: " << probeCachePath << std::endl;
        }
    }

    // Volume Pass (post-process fog)
    if (settings_.quality.enable_volume_pass) {
        volume_pass_ = std::make_unique<volume::VolumePass>();
        volume::VolumeRuntimeParams volumeParams{};
        if (!volume_pass_->Initialize(device_, render_width_, render_height_, volumeParams)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Volume] VolumePass init failed" << std::endl;
            volume_pass_.reset();
        }
    }

    // Volume Renderer (forward proxy cube + fragment ray march)
    if (settings_.quality.enable_volume_renderer) {
        volume_renderer_ = std::make_unique<volume::VolumeRenderer>();
        if (!volume_renderer_->Initialize(device_, render_width_, render_height_)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Volume] VolumeRenderer init failed" << std::endl;
            volume_renderer_.reset();
        }
    }

    // Froxel Fog (frustum-aligned volumetric fog)
    if (settings_.quality.enable_froxel_fog) {
        froxel_fog_pass_ = std::make_unique<volume::FroxelFogPass>();
        if (!froxel_fog_pass_->Initialize(device_, render_width_, render_height_, settings_.froxel)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[FroxelFog] Init failed" << std::endl;
            froxel_fog_pass_.reset();
        }
    }

    // Fluid Render (splat-based fluid surface)
    if (settings_.quality.enable_fluid_render || fluid_preview_studio_) {
        fluid_render_pass_ = std::make_unique<fluid::FluidRenderPass>();
        if (!fluid_render_pass_->Initialize(device_, render_width_, render_height_, settings_.fluid)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[FluidRender] Init failed" << std::endl;
            fluid_render_pass_.reset();
        } else {
            fluid_render_pass_->SetPreviewStudio(fluid_preview_studio_);
        }
    }

    // ========================================================================
    // X3/A6: 五轴接线收尾 —— 轴5 时域策略注入三缓存模块（EMA=现状默认，
    // 模块内 early-return，默认档零行为变化/零日志）；轴2（directional）/
    // 轴3（dfg_path）为 kernel 分支轴，字段已落位、分支点随 M6/T6.3 CB 化
    // （TODO，不做 shader 改动）；轴1 已在 SetLumenConfig 覆写 pass 开关；
    // 轴4 传播边在两处 Render 路径按 axes 门控（见 SC→DDGI AddPass 与
    // SPGI SetDDGIFallbackData 调用点）。
    // ========================================================================
    ApplyGIaxes(config.axes, ddgi_volumes_, ddgi_volume_count_,
                surface_cache_pass_, screen_probe_pass_);
}

void StandardRenderPipeline::ShutdownLumenPasses() {
    // Layout epochs are local to a SurfaceCachePass. Preserve the monotonic
    // upload revisions, but require new roots when the pass is replaced.
    static_light_cells_.roots.clear();
    // A drained rebuild can change grid or card capacity at the same origin.
    if (sc_ddgi_module_) sc_ddgi_module_->ReleaseProjectionBuffers();
    if (fluid_render_pass_) { fluid_render_pass_->Shutdown(); fluid_render_pass_.reset(); }
    if (froxel_fog_pass_) { froxel_fog_pass_->Shutdown(); froxel_fog_pass_.reset(); }
    if (volume_renderer_) { volume_renderer_->Shutdown(); volume_renderer_.reset(); }
    if (volume_pass_) { volume_pass_->Shutdown(); volume_pass_.reset(); }
    if (static_probe_volume_) { static_probe_volume_->Shutdown(); static_probe_volume_.reset(); }
    if (screen_probe_pass_) { screen_probe_pass_->Shutdown(); screen_probe_pass_.reset(); }
    if (surface_cache_pass_) { surface_cache_pass_->Shutdown(); surface_cache_pass_.reset(); }
    if (ssgi_pass_) { ssgi_pass_->Shutdown(); ssgi_pass_.reset(); }
    if (ssao_pass_) { ssao_pass_->Shutdown(); ssao_pass_.reset(); }
    for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
        if (ddgi_volumes_[vi]) { ddgi_volumes_[vi]->Shutdown(); ddgi_volumes_[vi].reset(); }
    }
    ddgi_volume_count_ = 0;
    ddgi_placement_field_.reset();
    // [WRC] 独立销毁（§1.2-2 文件属地禁令：与 DDGI 各自独立 block）。
    for (u32 vi = 0; vi < wrc_volume_count_; ++vi) {
        if (wrc_volumes_[vi]) { wrc_volumes_[vi]->Shutdown(); wrc_volumes_[vi].reset(); }
    }
    wrc_volume_count_ = 0;
}

// ============================================================================
// Per-frame Update
// ============================================================================

void StandardRenderPipeline::RecycleVulkanCommand(CommandBufferHandle handle, CommandBufferHandle& spare) {
    auto* cmd = GetCommandBuffer(handle);
    const auto reset = [&]() {
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
        static const bool retain = [] {
            const char* opt = std::getenv("PRIMAL_VK_RETAIN_RECORDING");
            return opt && std::strcmp(opt, "1") == 0;
        }();
        if (retain && device_->GetPlatform() == RHIPlatform::Vulkan)
            return static_cast<VulkanCommandBuffer*>(cmd)->ResetForReuse();
#endif
        return cmd->Reset();
    };
    // The final graphics fence has fired. Also consume the individual fence of
    // each preceding packet, retiring its staging blits before resetting it.
    if (spare == handles::INVALID_COMMAND_BUFFER && cmd &&
        (cmd->GetState() == CommandBufferState::Executed ||
         (cmd->GetState() == CommandBufferState::Submitted && cmd->WaitForCompletion())) &&
        reset()) {
        spare = handle;
        return;
    }
    device_->DestroyCommandBuffer(handle);
}

bool StandardRenderPipeline::BeginMainCommand(FrameCommand& command, CommandGpuTiming& timing,
                                               CommandBufferHandle* spare) {
    const auto handle = spare && *spare != handles::INVALID_COMMAND_BUFFER
        ? std::exchange(*spare, handles::INVALID_COMMAND_BUFFER)
        : device_->CreateCommandBuffer(CommandQueueType::Graphics);
    if (handle == handles::INVALID_COMMAND_BUFFER) return false;
    auto* cmd = GetCommandBuffer(handle);
    if (!cmd || !cmd->Initialize() || !timing.BeginCommand(*device_, *cmd)) {
        device_->DestroyCommandBuffer(handle);
        return false;
    }
    command.cmd = cmd;
    command.owned = handle;
    return true;
}

void StandardRenderPipeline::PrefetchDagCameraCut(const math::m4x4& target, u32 framesUntilCut) {
    if (streaming_manager_ && streaming_manager_->GetConfig().enable_dag_streaming)
        nanite::GPUDrivenDrawPipeline::Get().PrefetchDagCameraCut(target, framesUntilCut);
}

bool StandardRenderPipeline::UpdatePerFrame(RenderScene& scene, RenderView& view, bool lightingGraph, u32 slot,
                                            FrameCommand* command) {
    if (surface_cache_pass_) {
        // Consume the previous synchronous wait once, even if this view
        // cannot reuse it. Never transfer a host-owned recording.
        const bool synchronous = command && !command->cmd && !track_resource_submissions_ &&
            !borrowed_light_slots_ && !uncertain_submission_ && !editor_mode_ &&
            device_->GetPlatform() == RHIPlatform::Vulkan;
        surface_cache_pass_->BeginGeometryView(slot, synchronous);
    }
    // === Phase 3: ECS Camera → RenderView 同步 ===
    // 在读 view.GetViewMatrix() 之前先让 ECS Camera 组件覆盖 RenderView 的矩阵。
    // 如果场景里没有 Camera entity，SyncCamerasFromECS no-op，view 保留上游 caller
    // 设置的矩阵（保持旧行为兼容）。
    //
    // Editor camera 旁路：当 view.IsEditorCamera() 为 true 时，跳过 ECS 同步，
    // 否则场景里的 Camera entity 会每帧把 Editor Camera 的 view/projection
    // 覆盖掉，导致 orbit/pan/zoom 在画面上完全不可见。
    auto source = view.GetCameraSource();
    if (!view.IsEditorCamera()) {
        source.scene = scene_sync::SyncCamerasFromECS(view, view.GetSceneCameraEntityId());
    }

    // Prepare the requested pose locally. A deferred upload or card rebuild
    // must not advance the previous camera or reset an existing TAA history.
    auto candidateView = view.GetViewMatrix();
    // M1 采集多机位：按当前 take 应用相机偏移（PRIMAL_NEURAL_CAPTURE_CAM_PATH）。
    // 偏移在切镜检测之前生效——take 间瞬移自然触发 camera_cut，采集统计与
    // SPGI/TAA 时序历史随之复位。
    if (neural_capture_module_ && neural_capture_module_->IsInitialized() &&
        neural_capture_module_->IsActive()) {
        const math::v3 off = neural_capture_module_->GetTakeCameraOffset();
        if (off.x != 0.0f || off.y != 0.0f || off.z != 0.0f) {
            // view' = T(-off)·view：平移列 -= R·off（R 的列即 view 前 3 列）。
            const v4 c0 = math::column(candidateView, 0);
            const v4 c1 = math::column(candidateView, 1);
            const v4 c2 = math::column(candidateView, 2);
            math::set_elem(candidateView, 3, 0, math::elem(candidateView, 3, 0) - (c0.x * off.x + c1.x * off.y + c2.x * off.z));
            math::set_elem(candidateView, 3, 1, math::elem(candidateView, 3, 1) - (c0.y * off.x + c1.y * off.y + c2.y * off.z));
            math::set_elem(candidateView, 3, 2, math::elem(candidateView, 3, 2) - (c0.z * off.x + c1.z * off.y + c2.z * off.z));
        }
    }
    const auto candidatePosition = math::xyz(math::column(Inverse(candidateView), 3));
    const auto useForwardFallback = [&] {
        if (!editor_mode_ || !forward_renderer_) return false;
        LatchFrameCamera(candidateView, view.GetProjectionMatrix(), candidatePosition, source);
        return true;
    };

    // Publish registered ECS transforms before extracting this frame's draw
    // and shadow geometry. The legacy forward pass has its own later sync.
    if (product_world_gi_ && !model_lods_.empty()) {
        // Resolve the authored distance once, using the actual frame camera.
        // All consumers then see the same immutable geometry and cluster ranges.
        SyncEntitiesToRenderScene(scene, &candidatePosition);
    } else if (!product_world_gi_ && !editor_mode_ && forward_renderer_ &&
        (!static_entity_ids_.empty() || !pcg_entity_ids_.empty())) {
        cpu_stall_audit::Scope phase("render.sync_entities");
        SyncEntitiesToRenderScene(scene);
        forward_renderer_->SetRenderScene(&scene);
    }
    // Update scene snapshot
    if (scene_snapshot_) {
        // Lighting invalidation and draw extraction must use the same sampled revision.
        const u64 revision = scene.GeometryRevision();
        const bool trackTransforms = PatchSceneTransforms() && world_lights_enabled_ &&
            (device_->GetPlatform() == RHIPlatform::Metal || device_->GetPlatform() == RHIPlatform::Vulkan);
        const bool poseChanged = [&] {
            cpu_stall_audit::Scope phase("render.pose");
            return scene_snapshot_->PollSkinning(trackTransforms);
        }();
        const bool moved = poseChanged || (world_lights_enabled_ && revision != world_geometry_revision_);
        const bool tryMotion = trackTransforms && moved && frameCount_ && sc_registration_done_ &&
            !scene_snapshot_->HasPendingGeometry();
        if (moved) {
            if (!tryMotion) gi_history_dirty_ = true;
            if (sc_registration_done_ && has_offline_sdf_) {
                // A baked world field certifies the previous pose. Keep the
                // fitted probe bounds, but route traces to the runtime field
                // until a newly baked matching source is explicitly supplied.
                const auto none = rhi::handles::INVALID_RESOURCE;
                SetOfflineSDFSource(none, offline_sdf_origin_, offline_sdf_extent_, 0);
                for (auto& volume : ddgi_volumes_)
                    if (volume) volume->SetOfflineSDFSource(none, offline_sdf_origin_, offline_sdf_extent_, 0);
                for (auto& volume : wrc_volumes_)
                    if (volume) volume->SetOfflineSDFSource(none, offline_sdf_origin_, offline_sdf_extent_, 0);
                if (screen_probe_pass_)
                    screen_probe_pass_->SetOfflineSDFSource(none, offline_sdf_origin_, offline_sdf_extent_, 0);
            }
            nanite::GlobalSDF::Get().MarkAllCascadesForRevox(tryMotion);
        }
        // A replacement or a newly resident mesh can keep the proxy count
        // unchanged. Compare with the revision captured during extraction.
        if (!tryMotion && (moved || scene_snapshot_->NeedsFullRebuild(scene, revision)))
            scene_snapshot_->MarkFullRebuild();
        const auto bounceMaterialSignature = [this]() -> u64 {
            const auto& instances = scene_snapshot_->ActiveInstances();
            auto& draw = nanite::GPUDrivenDrawPipeline::Get();
            const u64 bindings[]{draw.GetMaterialDataBuffer(),draw.GetAlbedoTextureArray(),draw.GetNormalTextureArray()};
            u64 signature = instances.empty() ? 0 : rhi::card_surface_identity::Hash(bindings,sizeof(bindings));
            for (const auto& instance : instances) {
                const u64 digest = draw.GetWorldBounceMaterialDigest(instance.material_id);
                if (!digest) return 0;
                signature = rhi::card_surface_identity::Hash(&digest,sizeof(digest),signature);
            }
            return signature;
        };
        const bool reuseBounce = world_bounce_reference_.ReusesStaticInputs();
        if (reuseBounce && !scene_snapshot_->NeedsFullRebuild() &&
            world_bounce_material_signature_ != bounceMaterialSignature())
            scene_snapshot_->MarkFullRebuild();
        if (surface_cache_pass_ && surface_cache_pass_->StaticPagesEnabled()) {
            const auto& current = scene_snapshot_->ActiveInstances();
            bool changed = sc_material_signatures_.size() != current.size();
            for (u32 i = 0; i < current.size() && !changed; ++i)
                changed = sc_material_signatures_[i] != nanite::GPUDrivenDrawPipeline::Get().GetSurfaceBakeMaterialDigest(current[i].material_id);
            if (!world_lights_enabled_ && !scene_snapshot_->NeedsFullRebuild()) for (const auto& inst : current) {
                u8 flag = 0; game_entity::entity_id eid{inst.entity_id};
                transform::get_updated_components_flags(&eid, 1, &flag);
                changed |= flag != 0;
            }
            if (changed) scene_snapshot_->MarkFullRebuild();
        }
        if (tryMotion || scene_snapshot_->NeedsFullRebuild()) {
            // Rebind writes the shared culling staging buffers even before
            // asynchronous card registration succeeds. Preserve the old
            // snapshot and its retry flag until the previous copy completes.
            if (frameCount_) {
                cpu_stall_audit::Scope phase("render.scene_drain");
                // Only the synchronous Render path owns an empty prefix here.
                // The native present blit reads the final target, not scene data.
                if (trackTransforms && command && !command->cmd && !borrowed_light_slots_ &&
                    !track_resource_submissions_ && !uncertain_submission_ &&
                    device_->SceneSubmissionsComplete()) {
                    if (renderGraph_) renderGraph_->CompleteTrackedResourcesAfterWait(false);
                } else if (!DrainResourceSubmissions()) return false;
            }
            nanite::GPUDrivenDrawPipeline::Get().CompleteDagUploadsAfterWait();
            const auto previousPose = scene_snapshot_->GetDepthIdentity();
            u32 missingGeometry = 0;
            auto* missing = product_world_gi_ && !editor_mode_ ? &missingGeometry : nullptr;
            const bool refreshed = tryMotion ? scene_snapshot_->RefreshTransforms(scene, revision, missing)
                                             : scene_snapshot_->Rebind(scene, revision, missing);
            if (!refreshed) {
                if (missingGeometry) {
                    PRIMAL_LOG_STREAM(Warn, "Render") << "[MissingGeometry] revision=" << revision
                        << " unresolved=" << missingGeometry << " retained_clusters=" << scene_snapshot_->GetClusterRefCount();
                    retry_reason_ = RetryReason::PendingGeometry;
                    return false;
                }
                // A writer won the race during the drain. Retry lighting and
                // extraction together without publishing the fallback camera.
                if (scene.GeometryRevision() != revision) return false;
                if (surface_cache_pass_) surface_cache_pass_->InvalidateGeometryScene();
                scene_snapshot_->MarkFullRebuild();
                return useForwardFallback();
            }
            // Current merged geometry must exist before the first culling pass reads the new snapshot.
            auto& geometry = nanite::GPUDrivenDrawPipeline::Get();
            const auto previousMeshlets = geometry.GetMeshletRevision();
            // Only the untracked synchronous path above waited for device
            // idle. A pipeline-local fence cannot retire another view's reads.
            const bool patchDraw = tryMotion && scene_snapshot_->CanPatchDrawInstances() &&
                                   !track_resource_submissions_;
            if (cpu_stall_audit::Scope phase("render.draw_geometry");
                geometry.IsInitialized() &&
                !geometry.TryUpdateGeometryData(*scene_snapshot_, true, patchDraw ? &previousPose : nullptr,
                    [&] {
                        if (!frameCount_ && culling_pipeline_)
                            culling_pipeline_->RequestDagStreaming(*scene_snapshot_, candidateView,
                                                                   view.GetProjectionMatrix(), true);
                    })) {
                if (surface_cache_pass_) surface_cache_pass_->InvalidateGeometryScene();
                scene_snapshot_->MarkFullRebuild();
                return useForwardFallback();
            }
            if (!moved && (previousPose != scene_snapshot_->GetDepthIdentity() ||
                           previousMeshlets != geometry.GetMeshletRevision()))
                nanite::GlobalSDF::Get().MarkAllCascadesForRevox();
            ++surface_scene_epoch_;
            if (tryMotion) {
                // Only a committed layout match certifies local motion. Geometry,
                // SDF and shadow consumers still see the new scene epoch.
                if (!scene_snapshot_->LastUpdateWasPartial()) gi_history_dirty_ = true;
                else if (reuseBounce) world_bounce_reference_.SetMotionEpoch(surface_scene_epoch_);
                else if (!gi_history_dirty_ && !scene_snapshot_->ChangedInstances().empty()) {
                    // Surface transport traces current deferred lighting. Let
                    // SSGI reproject and clip its history, and leave DDGI's
                    // existing convergence window intact during local motion.
                    // Lighting edits, camera cuts and submission gaps still
                    // invalidate history independently. Measured SPGI also
                    // traces current direct light and reprojects probe history.
                    if (ddgi_pass_ && ddgi_pass_->UsesMeasuredVisibility() &&
                        lumen::UseSurfaceTransport(device_->GetPlatform(), settings_.lumen) &&
                        LocalProbeMotion(*scene_snapshot_, previousPose, ddgi_pass_->GetParams().probe_spacing)) {
                        if (play_diffuse_ != FusionInputs::RequiredDiffuse::ScreenProbeAndDDGI &&
                            screen_probe_pass_ && screen_probe_pass_->IsInitialized())
                            screen_probe_pass_->RequestTemporalReset();
                    } else {
                        for (u32 vi = 0; vi < ddgi_volume_count_; ++vi)
                            if (ddgi_volumes_[vi]) ddgi_volumes_[vi]->NotifyLightingChanged(static_cast<u32>(frameCount_));
                        ResetScreenSpaceGIHistory();
                        PRIMAL_LOG_STREAM(Info, "Render") << "[ProbeMotion] unbounded visibility at frame " << frameCount_;
                    }
                }
            }
            // A persisted scene has no live mesh owners. Start the motion path
            // on the initial pose so the first edit can reuse the packed BLAS.
            const bool movingGeometry = trackTransforms || (moved && sc_registration_done_);
            world_geometry_revision_ = revision;
            if (reuseBounce) {
                // Rebind and material registration can replace both IDs and arrays.
                // Remember the bindings actually consumed by this frame.
                const u64 signature = bounceMaterialSignature();
                if (world_bounce_material_signature_ != signature) gi_history_dirty_ = true;
                world_bounce_material_signature_ = signature;
            }
            sc_material_signatures_.clear();
            if (surface_cache_pass_ && surface_cache_pass_->StaticPagesEnabled()) {
                for (const auto& inst : scene_snapshot_->ActiveInstances())
                    sc_material_signatures_.push_back(geometry.GetSurfaceBakeMaterialDigest(inst.material_id));
            }
            scene_snapshot_->ClearFullRebuildFlag();
            UpdateStaticProbeFit(scene);
            // The editor can submit an empty forward view before publishing
            // the Play proxies. Wait for the first populated snapshot.
            if (ddgi_waiting_for_snapshot_ && !scene_snapshot_->HasPendingGeometry() &&
                !scene_snapshot_->ActiveInstances().empty()) {
                // No earlier volume exists to drain. Publish it before card
                // registration and before this frame records any GI dispatch.
                InitializeDDGIVolumes();
                if (!ddgi_pass_) {
                    scene_snapshot_->MarkFullRebuild();
                    return false;
                }
                ddgi_waiting_for_snapshot_ = false;
                ApplyGIaxes(settings_.lumen.axes, ddgi_volumes_, ddgi_volume_count_,
                            surface_cache_pass_, screen_probe_pass_);
            }

            // Phase 1 (Lumen architecture): register real mesh bounds with
            // the Surface Cache CardGenerator. Each scene instance gets its
            // own cards at appropriate resolution — replacing the 2 large
            // test AABBs from Initialize. This is the single biggest
            // improvement to SC atlas coverage and per-mesh detail.
            if (surface_cache_pass_ && surface_cache_pass_->IsInitialized()) {
                auto& cardGen = surface_cache_pass_->GetCardGenerator();
                const auto& instances = scene_snapshot_->ActiveInstances();

                // ==========================================================
                // [SC 卡片 Lumen 对齐 Phase 2]（2026-09-19 计划，WRC 遗留
                // #5）：content-ready 注册门禁。异步 mesh 加载完成前注册的
                // 实例拿不到紧致 AABB（回退球转立方体），松 AABB 使卡片投
                // 影面积过滤/分辨率公式产出漂移的卡片集合（374/256 运行间
                // 两态，256 卡态查询全灭）。首次注册推迟到快照内全部实例
                // 都有离线 bake 或有效 mesh 紧致 AABB；每帧重臂全量重建直
                // 至就绪。超时（PRIMAL_SC_REG_GATE_TIMEOUT，默认 600 帧）
                // 后按现状注册并告警，防几何永远缺 bounds 的资产卡死 SC。
                // ==========================================================
                bool doRegister = true;
                if (!sc_registration_done_) {
                    bool allContentReady = !instances.empty();
                    for (u32 i = 0; i < instances.size() && allContentReady; ++i) {
                        const auto& inst = instances[i];
                        if (prism::content::has_rhi_mesh_card_bake(inst.ResolveRHIMeshId()))
                            continue;
                        rhi::RHIGpuMesh* gateMesh = prism::content::get_rhi_gpu_mesh(inst.ResolveRHIMeshId());
                        const f32* gbmin = gateMesh ? gateMesh->GetBoundsMin() : nullptr;
                        const f32* gbmax = gateMesh ? gateMesh->GetBoundsMax() : nullptr;
                        // [R2.3 2026-09-20] 门禁判据收口：只等"mesh 未加载"
                        //（gateMesh==null，异步内容真正的 pending 信号）。
                        // 4 个退化 mesh 实测 bounds ≈ (0,0,0)-(-1e-9,0,0)（4 顶
                        // 点面片加载器退化路径，含 -ε 负向浮点尾差）——退化视为
                        // 显式降级：RegisterMesh 后 view_area 过滤自然产出 0 张卡
                        //（优于球转立方体松 AABB 卡）。
                        // [2026-09-22 二次收口] bounds 倒置（max < min，如实例
                        // 336 的 (0,6.6e28,0)-(0,0,0) 垃圾 bounds）同样视为显式
                        // 退化而非 pending——此前被误判为 pending 使门禁无限推
                        // 迟（SPGI 仅天空供给，take 内容退化为 0/1 二值），只能
                        // 靠 600 帧超时兜底。倒置 bounds 的实例在 view_area 过滤
                        // 中自然产出 0 卡，注册侧无副作用。
                        if (!(gbmin && gbmax)) {
                            allContentReady = false;
                            // [R2.3] 一次性诊断：门禁阻塞实例的 mesh bounds 状态
                            //（无 mesh / 全零 bounds / 平面 bounds）。
                            if (!sc_gate_diag_logged_) {
                                sc_gate_diag_logged_ = true;
                                PRIMAL_LOG_STREAM(Info, "Render")
                                    << "[LumenSC] gate block: inst=" << i
                                    << " geo=" << inst.geometry_id
                                    << " mesh=" << (gateMesh ? "yes" : "null")
                                    << " bounds="
                                    << (gbmin && gbmax
                                        ? "(" + std::to_string(gbmin[0]) + "," + std::to_string(gbmin[1]) + "," + std::to_string(gbmin[2]) + ")-(" + std::to_string(gbmax[0]) + "," + std::to_string(gbmax[1]) + "," + std::to_string(gbmax[2]) + ")"
                                        : std::string("n/a"))
                                    << std::endl;
                            }
                        }
                    }
                    static const u32 kGateTimeout = [] {
                        const char* e = std::getenv("PRIMAL_SC_REG_GATE_TIMEOUT");
                        return e ? (u32)std::max(1, atoi(e)) : 600u;
                    }();
                    if (!allContentReady && sc_registration_deferred_frames_ < kGateTimeout) {
                        if (sc_registration_deferred_frames_ == 0) {
                            PRIMAL_LOG_STREAM(Info, "Render")
                                << "[LumenSC] Content-ready gate: deferring first card"
                                << " registration (async mesh content pending, timeout "
                                << kGateTimeout << " frames)." << std::endl;
                        }
                        ++sc_registration_deferred_frames_;
                        scene_snapshot_->MarkFullRebuild();   // 下一帧重试
                        doRegister = false;
                    }
                }

                // Failed uploads are not deferred empty inputs. Retry them
                // before allowing even a placeholder SC view to be consumed.
                if (!doRegister && !cardGen.HasValidUpload()) return false;
                if (doRegister) {
                    cpu_stall_audit::Scope registration("render.surface_registration");
                    if (!sc_registration_done_ && sc_registration_deferred_frames_ > 0) {
                        PRIMAL_LOG_STREAM(Info, "Render")
                            << "[LumenSC] Content-ready gate passed after "
                            << sc_registration_deferred_frames_ << " deferred frames."
                            << std::endl;
                    }
                    // The snapshot certifies the ordered owners and resource epoch.
                    // Only procedural boxes can be refitted without replacing the
                    // bake, page ownership and static-slot registrations.
                    const bool refitBoxes = tryMotion && !poseChanged && scene_snapshot_->LastUpdateWasPartial() &&
                        cardGen.HasValidUpload() && !cardGen.IsPageTableEnabled() &&
                        !cardGen.GetBakedMeshCount() && cardGen.GetFallbackMeshCount() == instances.size();
                    if (!refitBoxes) cardGen.ResetRegistrations();
                    const auto registerBox = [&](const math::v3& lo, const math::v3& hi, u32 i) {
                        if (refitBoxes) {
                            if (cardGen.RebuildInstance(i, lo, hi)) return true;
                            sc_registration_done_ = false;
                            scene_snapshot_->MarkFullRebuild();
                            return false;
                        }
                        cardGen.RegisterMesh(lo, hi, i);
                        return true;
                    };
                    // [F5 2026-09-20 能量不对称修复] 手工卡片 override 表——
                    // PRIMAL_SC_CARD_OVERRIDE="mesh_id:x0,y0,z0,x1,y1,z1[;...]"
                    //（世界系 AABB；多 mesh 用 ';' 分隔）。命中表项的实例
                    // 跳过离线 bake/回退推导，直接按 override AABB 走
                    // RegisterMesh 6 向发卡——服务单点实验（如单柱+墙+地面
                    // 强制高质量卡后 SC-only 观察梯度）。表为空 = 原行为；
                    // 非法条目告警忽略。
                    static const std::unordered_map<u32, std::pair<math::v3, math::v3>> scCardOverrides = [] {
                        std::unordered_map<u32, std::pair<math::v3, math::v3>> m;
                        if (const char* e = std::getenv("PRIMAL_SC_CARD_OVERRIDE")) {
                            std::stringstream ss(e);
                            std::string item;
                            while (std::getline(ss, item, ';')) {
                                if (item.empty()) continue;
                                float v[6] = {};
                                unsigned id = 0;
                                if (std::sscanf(item.c_str(), "%u:%f,%f,%f,%f,%f,%f",
                                                &id, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 7) {
                                    m[id] = {math::v3{v[0], v[1], v[2]}, math::v3{v[3], v[4], v[5]}};
                                } else {
                                    PRIMAL_LOG_STREAM(Error, "Render")
                                        << "[LumenSC] PRIMAL_SC_CARD_OVERRIDE: malformed entry '"
                                        << item << "' (ignored)" << std::endl;
                                }
                            }
                            if (!m.empty()) {
                                PRIMAL_LOG_STREAM(Info, "Render")
                                    << "[LumenSC] card override table active: " << m.size()
                                    << " mesh entrie(s)" << std::endl;
                            }
                        }
                        return m;
                    }();
                    const RenderSceneSnapshot::InstanceRange all{0, static_cast<u32>(instances.size())};
                    const auto ranges = refitBoxes ? scene_snapshot_->ChangedInstances() : std::span(&all, 1);
                    for (const auto range : ranges)
                    for (u32 i = range.first; i < range.first + range.count; ++i) {
                    const auto& inst = instances[i];
                    // [F5] override 表命中 → 手工 AABB 6 向发卡（优先级最高）。
                    if (auto it = scCardOverrides.find(inst.geometry_id); it != scCardOverrides.end()) {
                        if (!registerBox(it->second.first, it->second.second, i)) return false;
                        continue;
                    }
                    if (const auto* pose = scene_snapshot_->GetSkinPose(inst.entity_id)) {
                        // Offline cards describe the bind mesh, not this pose.
                        const auto& w = inst.world_matrix;
                        math::v3 half{};
                        for (u32 axis = 0; axis < 3; ++axis) {
                            const auto column = math::column(w, axis);
                            const float extent = axis == 0 ? pose->extent.x : axis == 1 ? pose->extent.y : pose->extent.z;
                            half += math::v3{std::abs(column.x), std::abs(column.y), std::abs(column.z)} * extent;
                        }
                        if (!registerBox(inst.bounds_center - half, inst.bounds_center + half, i)) return false;
                        continue;
                    }
                    // T4.2: prefer the mesh's offline card bake; fall back to
                    // the sphere-derived cube AABB when absent (procedural
                    // meshes, pre-T4.2 blobs, zero-occupancy geometry).
                    // Registration reads cards and digests only. Pin the immutable
                    // asset through the call instead of copying its surfels per pose.
                    const auto asset = refitBoxes ? nullptr :
                        prism::content::acquire_rhi_mesh_asset(inst.ResolveRHIMeshId());
                    if (asset && !asset->card_bake.cards.empty()) {
                        const auto& bake = asset->card_bake;
                        // [SC per-mesh 计划 P2] 双摘要键控静态页槽位；无页/
                        // 无合成能力 = INVALID → 原 capture 路径。
                        const u32 staticSlot = surface_cache_pass_
                            ? surface_cache_pass_->ResolveStaticSlot(bake.geometry_digest, bake.layout_digest,
                                nanite::GPUDrivenDrawPipeline::Get().GetSurfaceBakeMaterialDigest(inst.material_id))
                            : 0xFFFFFFFFu;
                        cardGen.RegisterMeshBaked(bake, inst.world_matrix, i, staticSlot);
                    } else {
                        // [WRC 计划 Stream E1]: fallback AABB 从 bounds_radius
                        // 球转立方体换 mesh 紧致 AABB——本地 bounds 经 world
                        // 轴展开（与 RegisterMeshBaked / detail-SDF 同配方）。
                        // 球转立方体把平板/细长网格的空体积全数包进卡片 AABB，
                        // 卡片分辨率与覆盖都被球半径主导。无 mesh bounds 时
                        // 保留球转立方体回退。
                        bool tightApplied = false;
                        if (rhi::RHIGpuMesh* mesh = prism::content::get_rhi_gpu_mesh(inst.ResolveRHIMeshId())) {
                            const f32* bmin = mesh->GetBoundsMin();
                            const f32* bmax = mesh->GetBoundsMax();
                            // [R1.3/R2.3 2026-09-20] 与 content-ready 门禁同判据：
                            // mesh 已加载即用其紧致 AABB（含平面/全零退化——
                            // view_area 过滤自然丢弃零面积朝向），球转立方体
                            // 回退仅留给 mesh 缺失/bounds 倒置（损坏）情形。
                            if (bmin && bmax &&
                                bmax[0] >= bmin[0] - 1e-4f && bmax[1] >= bmin[1] - 1e-4f &&
                                bmax[2] >= bmin[2] - 1e-4f) {
                                const math::v3 ext{ (bmax[0] - bmin[0]) * 0.5f,
                                                    (bmax[1] - bmin[1]) * 0.5f,
                                                    (bmax[2] - bmin[2]) * 0.5f };
                                const math::v3 lc{ (bmax[0] + bmin[0]) * 0.5f,
                                                   (bmax[1] + bmin[1]) * 0.5f,
                                                   (bmax[2] + bmin[2]) * 0.5f };
                                const math::m4x4& w = inst.world_matrix;
                                f32 we[3] = {0.f, 0.f, 0.f};
                                for (u32 k = 0; k < 3; ++k) {
                                    const math::v4 col = math::column(w, k);
                                    const f32 e = (k == 0) ? ext.x : (k == 1) ? ext.y : ext.z;
                                    we[0] += std::abs(col.x) * e;
                                    we[1] += std::abs(col.y) * e;
                                    we[2] += std::abs(col.z) * e;
                                }
                                const math::v4 cw = w * math::v4{lc.x, lc.y, lc.z, 1.0f};
                                const math::v3 wmin{cw.x - we[0], cw.y - we[1], cw.z - we[2]};
                                const math::v3 wmax{cw.x + we[0], cw.y + we[1], cw.z + we[2]};
                                if (!registerBox(wmin, wmax, i)) return false;
                                tightApplied = true;
                            }
                        }
                        if (!tightApplied) {
                            math::v3 aabbMin = inst.bounds_center - math::v3{inst.bounds_radius, inst.bounds_radius, inst.bounds_radius};
                            math::v3 aabbMax = inst.bounds_center + math::v3{inst.bounds_radius, inst.bounds_radius, inst.bounds_radius};
                            if (!registerBox(aabbMin, aabbMax, i)) return false;
                        }
                    }
                }
                    if(surface_cache_pass_ && (world_lights_enabled_ || surface_cache_pass_->WantsGeometryFirstHit() || environment_visibility_module_ || (ddgi_pass_ && ddgi_pass_->UsesMeasuredVisibility()))) {
                        cpu_stall_audit::Scope phase("render.scene_bvh_build");
                        // A full scene cache duplicates every validated mesh BLAS. On initial
                        // batched world registration pack those meshes once and build the top.
                        using GeometryBuild = lumen::SurfaceCachePass::GeometryBuild;
                        auto build = movingGeometry ? GeometryBuild::Moving : GeometryBuild::Cached;
                        if (!movingGeometry && !sc_registration_done_ && product_world_gi_ &&
                            world_lights_enabled_ && !editor_mode_ && culling_pipeline_ &&
                            nanite::GPUDrivenDrawPipeline::Get().IsBatchingEnabled() &&
                            culling_pipeline_->NeedsBatches(*scene_snapshot_) && culling_pipeline_->CanBatch(*scene_snapshot_))
                            build = GeometryBuild::Assemble;
                        using jobsystem::JobSystem;
                        const char* sah = std::getenv("PRIMAL_SC_SAH12");
                        const bool renderSah = build == GeometryBuild::Moving && sah && std::strcmp(sah, "1") == 0;
                        std::vector<id::id_type> preloadIds;
                        if (build == GeometryBuild::Assemble && JobSystem::IsRunning() && JobSystem::GetWorkerCount()) {
                            std::vector<id::id_type> meshes;
                            meshes.reserve(instances.size());
                            for (const auto& item : instances) meshes.push_back(item.ResolveRHIMeshId());
                            std::sort(meshes.begin(), meshes.end());
                            meshes.erase(std::unique(meshes.begin(), meshes.end()), meshes.end());
                            if (meshes.size() > 1) {
                                // Bound simultaneous cold builders and their temporary geometry.
                                const u32 count = static_cast<u32>(meshes.size());
                                std::atomic<u32> next{0};
                                auto jobs = JobSystem::ParallelFor(std::min(4u, count), [&](u32) {
                                    for (;;) {
                                        const u32 i = next.fetch_add(1, std::memory_order_relaxed);
                                        if (i >= count) break;
                                        prism::content::get_rhi_mesh_blas(meshes[i]);
                                    }
                                });
                                JobSystem::Wait(jobs);
                            }
                        } else if (build != GeometryBuild::Assemble && instances.size() >= 4) {
                            preloadIds.reserve(instances.size());
                            for (const auto& item : instances)
                                preloadIds.push_back(scene_snapshot_->GetSkinPose(item.entity_id)
                                    ? id::invalid_id : item.ResolveRHIMeshId());
                            prism::content::preload_rhi_mesh_blas(preloadIds);
                        }
                        // Gather in snapshot order. Missing or unscheduled loads take the normal path.
                        std::vector<ray_geometry::InstanceInput> geometryInstances;
                        geometryInstances.reserve(instances.size());
                        for(u32 id=0;id<instances.size();++id) {
                            const auto& item=instances[id];
                            if (const auto* pose = scene_snapshot_->GetSkinPose(item.entity_id))
                                geometryInstances.push_back({pose->mesh, item.world_matrix, id, pose->bind});
                            else if (id && instances[id-1].geometry_id == item.geometry_id &&
                                     geometryInstances.back().mesh && !geometryInstances.back().bind_mesh)
                                geometryInstances.push_back({geometryInstances.back().mesh, item.world_matrix, id});
                            else {
                                const auto mesh = preloadIds.empty() ? item.ResolveRHIMeshId() : preloadIds[id];
                                geometryInstances.push_back({prism::content::get_rhi_mesh_blas(mesh, renderSah),item.world_matrix,id});
                            }
                        }
                        if (!surface_cache_pass_->SetGeometryScene(geometryInstances, build) &&
                            world_lights_enabled_ && !geometryInstances.empty())
                            scene_snapshot_->MarkFullRebuild(); // retry incomplete streamed geometry
                    }
                    if (cpu_stall_audit::Scope phase("render.scene_card_allocation");
                        !cardGen.TryRebuildCardAllocation()) {
                        sc_registration_done_ = false;
                        surface_cache_pass_->InvalidateGeometryScene();
                        scene_snapshot_->MarkFullRebuild();
                        PRIMAL_LOG_STREAM(Error, "Render") << "[SurfaceCache] card upload incomplete, deferring frame";
                        return false;
                    }
                    sc_registration_done_ = true;
                    PRIMAL_LOG_STREAM(Info, "Render") << "[LumenSC] Registered " << instances.size()
                              << " scene instances with CardGenerator → "
                              << cardGen.GetCardCount() << " cards"
                              << " | cards source = baked (" << cardGen.GetBakedMeshCount()
                              << " meshes) / fallback (" << cardGen.GetFallbackMeshCount()
                              << " meshes)"
                              << " | truncated_by_max_cards (" << cardGen.GetCapacityTruncatedMeshCount()
                              << " meshes)" << std::endl;

                    // ======================================================
                    // [SC 卡片 Lumen 对齐 Phase 4] fallback 政策：cook 必带
                    // bake。无 CDBK 的 blob 走 AABB fallback——把计数升级为
                    // Warn（首次注册各告警一次），便于发现漏烘资产。
                    // ======================================================
                    if (cardGen.GetFallbackMeshCount() > 0 && !sc_registration_warned_) {
                        sc_registration_warned_ = true;
                        PRIMAL_LOG_STREAM(Warn, "Render")
                            << "[LumenSC] " << cardGen.GetFallbackMeshCount() << "/"
                            << instances.size() << " meshes have no offline card bake"
                            << " (CDBK) — AABB fallback in use. Policy: cook must"
                            << " carry bake; repair via `primal-engine bake-cards`."
                            << std::endl;
                    }
                }

        // [WRC 计划 Stream E2]: dirty-transform GI invalidation 改事件驱动
        // （每帧查询变换脏旗标——旗标即事件源，30 帧冷却废除），增量路径：
        // 脏实体的 SC 卡片经 CardGenerator::RebuildInstance 单实例重建，
        // snapshot 全量 Rebind 与 GlobalSDF revox / probe boost 保持原语义。
        if (!world_lights_enabled_) {
            static u32 lastDirtyRebuildFrame = 0;
            bool anyDirty = false;
            // Proxies without a cluster cache were skipped during extraction.
            // Card indices always refer to the published instance array.
            for (u32 pi = 0; pi < instances.size(); ++pi) {
                u8 flag = 0;
                const auto& inst = instances[pi];
                game_entity::entity_id eid{ inst.entity_id };
                transform::get_updated_components_flags(&eid, 1, &flag);
                if (flag == 0) continue;
                anyDirty = true;
                // E2 增量：脏实例的注册 AABB 立即更新（紧致 AABB 配方同上，
                // 失败回退球转立方体）。allocation_dirty_ 触发下一次
                // RebuildCardAllocation（Rebind 重建帧内先于注册循环执行）。
                if (surface_cache_pass_ && surface_cache_pass_->IsInitialized()) {
                    if (surface_cache_pass_->StaticPagesEnabled()) continue;
                    auto& cardGen = surface_cache_pass_->GetCardGenerator();
                    {
                        math::v3 mn = inst.bounds_center - math::v3{inst.bounds_radius, inst.bounds_radius, inst.bounds_radius};
                        math::v3 mx = inst.bounds_center + math::v3{inst.bounds_radius, inst.bounds_radius, inst.bounds_radius};
                        if (rhi::RHIGpuMesh* mesh = prism::content::get_rhi_gpu_mesh(inst.ResolveRHIMeshId())) {
                            const f32* bmin = mesh->GetBoundsMin();
                            const f32* bmax = mesh->GetBoundsMax();
                            if (bmin && bmax && bmax[0] > bmin[0] && bmax[1] > bmin[1] && bmax[2] > bmin[2]) {
                                const math::v3 ext{ (bmax[0] - bmin[0]) * 0.5f,
                                                    (bmax[1] - bmin[1]) * 0.5f,
                                                    (bmax[2] - bmin[2]) * 0.5f };
                                const math::v3 lc{ (bmax[0] + bmin[0]) * 0.5f,
                                                   (bmax[1] + bmin[1]) * 0.5f,
                                                   (bmax[2] + bmin[2]) * 0.5f };
                                const math::m4x4& w = inst.world_matrix;
                                f32 we[3] = {0.f, 0.f, 0.f};
                                for (u32 k = 0; k < 3; ++k) {
                                    const math::v4 col = math::column(w, k);
                                    const f32 e = (k == 0) ? ext.x : (k == 1) ? ext.y : ext.z;
                                    we[0] += std::abs(col.x) * e;
                                    we[1] += std::abs(col.y) * e;
                                    we[2] += std::abs(col.z) * e;
                                }
                                const math::v4 cw = w * math::v4{lc.x, lc.y, lc.z, 1.0f};
                                mn = {cw.x - we[0], cw.y - we[1], cw.z - we[2]};
                                mx = {cw.x + we[0], cw.y + we[1], cw.z + we[2]};
                            }
                        }
                        cardGen.RebuildInstance(pi, mn, mx);
                    }
                }
            }
            if (anyDirty && frameCount_ != lastDirtyRebuildFrame) {
                if(surface_cache_pass_ && (world_lights_enabled_ || surface_cache_pass_->WantsGeometryFirstHit() || environment_visibility_module_ || (ddgi_pass_ && ddgi_pass_->UsesMeasuredVisibility())))
                    surface_cache_pass_->InvalidateGeometryScene();
                lastDirtyRebuildFrame = static_cast<u32>(frameCount_);
                scene_snapshot_->MarkFullRebuild();
                nanite::GlobalSDF::Get().MarkAllCascadesForRevox();
                if (ddgi_pass_ && ddgi_pass_->IsInitialized())
                    ddgi_pass_->BoostProbePriority();
                ResetScreenSpaceGIHistory();
                PRIMAL_LOG_STREAM(Info, "Render")
                    << "[Lumen] Dirty transform (event-driven) — incremental "
                    << "card rebuild + revox+probe boost." << std::endl;
            }
        }            }
        }
    }

    // T4.3: per-mesh detail-SDF slot selection (first slice of detail
    // tracing, PRIMAL_DDGI_DETAIL_SDF=1). Up to 4 instances whose per-mesh
    // SDF textures intersect the DDGI volume, scored by intersection volume;
    // the split SDF trace refines coarse hits against them and derives
    // gradient normals consumed by finalize.
    {
        static const bool detailSDFEnabled =
            (std::getenv("PRIMAL_DDGI_DETAIL_SDF") != nullptr);
        if (ddgi_pass_ && ddgi_pass_->IsInitialized() && detailSDFEnabled && scene_snapshot_) {
            constexpr u32 kMaxSlots = lumen::LumenDDGIPass::kDetailSDFSlots;
            math::v3 volMin, volMax;
            ddgi_pass_->GetVolumeAABB(volMin, volMax);

            struct Candidate { f32 score; u32 index; };
            Candidate cands[kMaxSlots] = {};
            u32 candCount = 0;
            u32 worstSlot = 0;

            const auto& instances = scene_snapshot_->ActiveInstances();
            for (u32 i = 0; i < instances.size(); ++i) {
                const auto& inst = instances[i];
                rhi::RHIGpuMesh* mesh = prism::content::get_rhi_gpu_mesh(inst.ResolveRHIMeshId());
                // The offline detail field only represents the bind pose.
                if (scene_snapshot_->GetSkinPose(inst.entity_id) || !mesh ||
                    mesh->GetSDFTexture() == handles::INVALID_RESOURCE) continue;

                // Mesh-local SDF bounds → world AABB (axis-expanded extents
                // under rotation+scale, same recipe as RegisterMeshBaked).
                const f32* bmin = mesh->GetBoundsMin();
                const f32* bmax = mesh->GetBoundsMax();
                const math::v3 ext{ (bmax[0] - bmin[0]) * 0.5f,
                                    (bmax[1] - bmin[1]) * 0.5f,
                                    (bmax[2] - bmin[2]) * 0.5f };
                const math::v3 lc{ (bmax[0] + bmin[0]) * 0.5f,
                                   (bmax[1] + bmin[1]) * 0.5f,
                                   (bmax[2] + bmin[2]) * 0.5f };
                const math::m4x4& w = inst.world_matrix;
                f32 we[3] = {0.f, 0.f, 0.f};
                for (u32 k = 0; k < 3; ++k) {
                    const math::v4 col = math::column(w, k);
                    const f32 e = (k == 0) ? ext.x : (k == 1) ? ext.y : ext.z;
                    we[0] += std::abs(col.x) * e;
                    we[1] += std::abs(col.y) * e;
                    we[2] += std::abs(col.z) * e;
                }
                const math::v4 cw = w * math::v4{lc.x, lc.y, lc.z, 1.0f};
                const math::v3 wmin{cw.x - we[0], cw.y - we[1], cw.z - we[2]};
                const math::v3 wmax{cw.x + we[0], cw.y + we[1], cw.z + we[2]};

                // Score = world-AABB ∩ DDGI-volume intersection volume.
                const math::v3 imin{std::max(wmin.x, volMin.x), std::max(wmin.y, volMin.y), std::max(wmin.z, volMin.z)};
                const math::v3 imax{std::min(wmax.x, volMax.x), std::min(wmax.y, volMax.y), std::min(wmax.z, volMax.z)};
                const f32 vx = imax.x - imin.x, vy = imax.y - imin.y, vz = imax.z - imin.z;
                if (vx <= 0.f || vy <= 0.f || vz <= 0.f) continue;
                const f32 score = vx * vy * vz;

                if (candCount < kMaxSlots) {
                    cands[candCount++] = {score, i};
                    if (candCount == kMaxSlots) {
                        worstSlot = 0;
                        for (u32 s = 1; s < kMaxSlots; ++s)
                            if (cands[s].score < cands[worstSlot].score) worstSlot = s;
                    }
                } else if (score > cands[worstSlot].score) {
                    cands[worstSlot] = {score, i};
                    worstSlot = 0;
                    for (u32 s = 1; s < kMaxSlots; ++s)
                        if (cands[s].score < cands[worstSlot].score) worstSlot = s;
                }
            }

            if (candCount > 0) {
                lumen::LumenDDGIPass::DetailSDFSlot slots[kMaxSlots] = {};
                rhi::ResourceHandle texs[kMaxSlots] = {
                    handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
                    handles::INVALID_RESOURCE, handles::INVALID_RESOURCE };
                for (u32 s = 0; s < candCount; ++s) {
                    const auto& inst = instances[cands[s].index];
                    rhi::RHIGpuMesh* mesh = prism::content::get_rhi_gpu_mesh(inst.ResolveRHIMeshId());
                    if (!mesh) continue;

                    slots[s].inv_world = Inverse(inst.world_matrix);
                    // Normal-matrix rows = columns of inv_world: for
                    // column-major M, n_world = (M₃ₓ₃⁻¹)ᵀ n_local, applied as
                    // Σ_j inv.columns[j] * g_j — exactly the shader's row form.
                    slots[s].normal_matrix[0] = math::column(slots[s].inv_world, 0);
                    slots[s].normal_matrix[1] = math::column(slots[s].inv_world, 1);
                    slots[s].normal_matrix[2] = math::column(slots[s].inv_world, 2);

                    const f32* bmin = mesh->GetBoundsMin();
                    const f32* bmax = mesh->GetBoundsMax();
                    slots[s].bounds_min = math::v4{bmin[0], bmin[1], bmin[2], 0.f};
                    slots[s].bounds_max = math::v4{bmax[0], bmax[1], bmax[2], 0.f};
                    // Decode params: max_dim = padded bounds max extent / 1.4
                    // (ContentTools uniform 20% padding); voxel = extent/res.
                    const f32 ex = bmax[0] - bmin[0], ey = bmax[1] - bmin[1], ez = bmax[2] - bmin[2];
                    const f32 maxExt = std::max({ex, ey, ez});
                    const u32 res = mesh->GetSDFResolution()[0];
                    slots[s].params = math::v4{
                        (f32)res, maxExt / 1.4f,
                        mesh->IsSDFSigned() ? 1.0f : 0.0f,
                        maxExt / (f32)std::max(res, 1u)};
                    texs[s] = mesh->GetSDFTexture();
                }
                        ddgi_pass_->SetDetailSDFSlots(texs, slots, candCount);
                        // T4.3 二批: mirror into the SPGI pass (POD-identical
                        // slot layout; distance-only refinement on its side).
                        if (screen_probe_pass_ && screen_probe_pass_->IsInitialized()) {
                            static_assert(sizeof(lumen::ScreenProbeGIPass::DetailSDFSlot) ==
                                          sizeof(lumen::LumenDDGIPass::DetailSDFSlot),
                                          "detail slot POD drift");
                            lumen::ScreenProbeGIPass::DetailSDFSlot spgiSlots[kMaxSlots];
                            memcpy(spgiSlots, slots, sizeof(spgiSlots));
                            screen_probe_pass_->SetDetailSDFSlots(texs, spgiSlots, candCount);
                        }
                        static u32 lastLogged = 0xFFFFFFFFu;
                        if (candCount != lastLogged) {
                            lastLogged = candCount;
                            PRIMAL_LOG_STREAM(Info, "Render")
                                << "[LumenDDGI] T4.3 detail-SDF slots active = " << candCount
                                << "/" << kMaxSlots << std::endl;
                        }
                    } else {
                        ddgi_pass_->SetDetailSDFSlots(nullptr, nullptr, 0);
                        if (screen_probe_pass_ && screen_probe_pass_->IsInitialized())
                            screen_probe_pass_->SetDetailSDFSlots(nullptr, nullptr, 0);
                // One-shot diagnostics: why no slot activated.
                static bool diagLogged = false;
                if (!diagLogged && !scene_snapshot_->ActiveInstances().empty()) {
                    diagLogged = true;
                    u32 meshNull = 0, texInvalid = 0, total = 0;
                    const auto& insts = scene_snapshot_->ActiveInstances();
                    for (u32 i = 0; i < insts.size(); ++i) {
                        ++total;
                        rhi::RHIGpuMesh* mesh = prism::content::get_rhi_gpu_mesh(insts[i].ResolveRHIMeshId());
                        if (!mesh) { ++meshNull; continue; }
                        if (mesh->GetSDFTexture() == handles::INVALID_RESOURCE) ++texInvalid;
                    }
                    PRIMAL_LOG_STREAM(Info, "Render")
                        << "[LumenDDGI] T4.3 detail-SDF: " << total << " instances, "
                        << meshNull << " no GPU mesh, " << texInvalid << " mesh w/o SDF texture"
                        << std::endl;
                }
            }
        }
    }

    // Phase 9.3b: Give GPUDrivenDrawPipeline access to the RenderScene so
    // DrawStreamingMeshes can iterate GetStreamingMeshes() during Execute.
    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
    gpuDraw.SetRenderScene(&scene);

    // Update GlobalSDF cascade origins
    auto& globalSDF = nanite::GlobalSDF::Get();
    if (globalSDF.IsInitialized() && scene_snapshot_) {
        globalSDF.Update(*scene_snapshot_, frameCount_, candidatePosition);
    }

    // PCG SDF readback: consume previous frame's GPU data
    if (pcg_sdf_readback_initialized_) {
        pcg_sdf_readback_.ReadbackData();
    }

    // DDGI probe origin stays fixed at world origin (matches TestNaniteStreamingPipeline).
    // UpdateProbeOrigin causes relocation shifts that reset irradiance data, producing
    // "light turning off" artifacts in shadowed areas. The static grid (32x16x32 = 124
    // units coverage) is large enough for Sponza (~30 units).
    // if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
    //     ddgi_pass_->UpdateProbeOrigin(camera_position_);
    // }

    // Reset the GI histories before reserving a borrowed recording.
    // The editor's forward bounds draw never records a probe update.
    const bool forwardWarmup = editor_mode_ && forward_renderer_ && ddgi_pass_ &&
                               ddgi_pass_->GetParams().seed_bounce_count;
    if (!forwardWarmup && !TryLatchGIContentReady()) return false;

    // Both render entry points go through this preparation before encoding
    // any WRC consumer. The card rebuilder has already covered the last read.
    if (wrc_volume_count_ && wrc_volumes_[0] && wrc_volumes_[0]->IsInitialized() &&
        surface_cache_pass_ && surface_cache_pass_->IsInitialized() && NeedsWorldRadianceCache()) {
        const auto& cards = surface_cache_pass_->GetCardGenerator();
        if (!cards.HasValidUpload() || !wrc_volumes_[0]->UpdateProbeCardList(
                cards.GetCards().data(), cards.GetCardCount(), cards.GetAllocationEpoch())) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[WRC] probe card table unavailable, deferring frame";
            return false;
        }
    }

    // Resolve the baked-lighting path once, before deciding whether this
    // view needs Surface Cache scratch. A deferred frame never builds a graph.
    if (lightingGraph && !(editor_mode_ && forward_renderer_) && lightmap_module_) {
        ConsumePendingLightmapLoad();
        lightmap_module_->UpdateFrame(scene);
    }

    batch_main_view_ = false;
    if (!(editor_mode_ && forward_renderer_) && culling_pipeline_ && scene_snapshot_ && gpuDraw.IsInitialized()) {
        // Each enabled view needs its own complete list. Never turn off a
        // requested shadow or reflection pass to make a scene fit.
        const bool geometryBatches = culling_pipeline_->NeedsBatches(*scene_snapshot_);
        if (geometryBatches || gpuDraw.NeedsMaterialBatches() ||
            (!gpuDraw.HasDagGeometry() && culling_pipeline_->PreferMixedStatic(*scene_snapshot_))) {
            batch_main_view_ = (!geometryBatches || gpuDraw.IsBatchingEnabled()) && !editor_mode_ &&
                settings_.quality.IsPassEnabled(RenderPassID::DeferredLighting) &&
                (!settings_.quality.IsPassEnabled(RenderPassID::Shadow) || shadow_module_) &&
                !(surface_cache_pass_ && surface_cache_pass_->IsInitialized() &&
                  surface_cache_pass_->GetCardGenerator().GetCapacityTruncatedMeshCount());
            if (!batch_main_view_ && gpuDraw.NeedsMaterialBatches()) return false;
        }
        if (!batch_main_view_ && !culling_pipeline_->FitsDispatch(*scene_snapshot_)) return false;
        if (lightingGraph && gpuDraw.NeedsCardBatches() && surface_cache_pass_ && !LightmapExclusive()) {
            const u64 epoch = world_bounce_reference_.ReusesStaticInputs() && world_bounce_material_signature_
                ? surface_scene_epoch_ : 0;
            const auto budget = surface_cache_pass_->CheckCardBudget(*scene_snapshot_, static_cast<u32>(frameCount_), epoch);
            if (budget == lumen::SurfaceCachePass::CardBudget::Insufficient) retry_reason_ = RetryReason::CardBudget;
            if (budget != lumen::SurfaceCachePass::CardBudget::Ready) return false;
        }
        if (batch_main_view_) {
            if (command && product_world_gi_ && lightingGraph && !borrowed_light_slots_ && world_shadow_pages_ &&
                !world_shadow_atlas_.Prepare(*device_, *scene_snapshot_, world_light_records_, slot, world_shadow_pages_)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] missing local shadow atlas for slot " << slot;
                retry_reason_ = RetryReason::ShadowPages;
                return false;
            }
            using Preparation = nanite::GPUCullingPipeline::BatchPreparation;
            const auto result = culling_pipeline_->PrepareBatches(*scene_snapshot_, slot, world_light_records_);
            if (result == Preparation::MapFailed) retry_reason_ = RetryReason::BatchMap;
            if (result != Preparation::Ready) return false;

            // In the synchronous Player the first commands only copy snapshot
            // buffers and dispatch culling against the previous, read-only HZB.
            // Record them before advancing the camera or building any GI passes.
            const auto platform = device_->GetPlatform();
            // A change of texture bindings alone needs neither early geometry
            // recording nor extra shadow passes. Keep the normal culling pass.
            if (geometryBatches && command && product_world_gi_ && lightingGraph && !borrowed_light_slots_ &&
                !gpuDraw.HasMergedSkinning() &&
                (platform == RHIPlatform::Metal || platform == RHIPlatform::Vulkan)) {
                const bool external = command->cmd != nullptr;
                if (!external && !BeginMainCommand(*command)) return false;
                cpu_stall_audit::Scope phase("render.culling");
                gpuDraw.SetJitterEnabled(taa_jitter_enabled_ && !fluid_preview_studio_ &&
                    !std::getenv("TAA_OFF") && !(external && std::getenv("PRIMAL_LEGACY_POST")));
                const auto jitter = gpuDraw.RasterJitterNDC(static_cast<u32>(frameCount_), jitter_sample_offset_);
                if (!culling_pipeline_->ExecuteBatched(command->cmd, *scene_snapshot_, candidateView,
                                                       view.GetProjectionMatrix(), slot, jitter)) {
                    scene_snapshot_->ResolveUpload(false);
                    retry_reason_ = RetryReason::BatchRecording;
                    return false;
                }
                command->batchesRecorded = true;
            }
        }
    }

    LatchFrameCamera(candidateView, view.GetProjectionMatrix(), candidatePosition, source);
    if (culling_pipeline_ && scene_snapshot_ && streaming_manager_ && streaming_manager_->GetConfig().enable_dag_streaming)
        culling_pipeline_->RequestDagStreaming(*scene_snapshot_, view_matrix_, proj_matrix_, camera_cut_this_frame_);
    if (streaming_manager_) streaming_manager_->UpdateLRU(frameCount_, camera_position_);
    return true;
}

// Publish the pose only when the selected rendering path can record it.
void StandardRenderPipeline::LatchFrameCamera(const m4x4& view, const m4x4& projection, const v3& position,
                                              RenderView::CameraSource source) {
    prev_view_matrix_ = view_matrix_;
    prev_proj_matrix_ = proj_matrix_;
    view_matrix_ = view;
    proj_matrix_ = projection;
    camera_position_ = position;

    // A10/A11: camera-cut detection. A large inter-frame jump in the view
    // basis/translation makes every temporal reprojection (TAA/SPGI/DDGI/
    // SSGI/GTAO) read garbage history. On a cut: re-latch prev := current so
    // reprojection degenerates to identity for exactly one frame, flag the
    // frame, and drop TAA history (the worst smearer).
    camera_cut_this_frame_ = false;
    if (!prev_matrices_valid_) {
        prev_view_matrix_ = view_matrix_;
        prev_proj_matrix_ = proj_matrix_;
        prev_matrices_valid_ = true;
        camera_cut_this_frame_ = true;   // first frame: no history to reuse
    } else {
        const m4x4& a = prev_view_matrix_;
        const m4x4& b = view_matrix_;
        float maxDelta = 0.0f;
        for (u32 c = 0; c < 4; ++c) {
            const v4 ca = math::column(a, c);
            const v4 cb = math::column(b, c);
            maxDelta = std::max(maxDelta, std::abs(ca.x - cb.x));
            maxDelta = std::max(maxDelta, std::abs(ca.y - cb.y));
            maxDelta = std::max(maxDelta, std::abs(ca.z - cb.z));
        }
        // View translation is -R^T·eye, so a cut swings it by scene-scale
        // units while real per-frame motion (orbit/pan) stays well below.
        // A 180° turn flips rotation rows by up to 2 — threshold 1.0 sits
        // between real motion and any cut.
        // Even co-located cameras can have independent lenses and histories.
        if (source != camera_source_ || maxDelta > 1.0f) {
            camera_cut_this_frame_ = true;
            prev_view_matrix_ = view_matrix_;
            prev_proj_matrix_ = proj_matrix_;
            PostProcess::ResetTAAHistory();
        }
    }
    camera_source_ = source;
    if (camera_cut_this_frame_) {
        has_prev_taa_view_proj_ = false;
        nanite::GPUDrivenDrawPipeline::Get().RestoreFrameHistory({});
    }

    static u32 viewDiag = 0;
    if (viewDiag < 3) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[Diag] View: col0=(" << math::elem(view_matrix_, 0, 0) << "," << math::elem(view_matrix_, 0, 1) << "," << math::elem(view_matrix_, 0, 2) << ")"
                  << " col1=(" << math::elem(view_matrix_, 1, 0) << "," << math::elem(view_matrix_, 1, 1) << "," << math::elem(view_matrix_, 1, 2) << ")"
                  << " col2=(" << math::elem(view_matrix_, 2, 0) << "," << math::elem(view_matrix_, 2, 1) << "," << math::elem(view_matrix_, 2, 2) << ")"
                  << " col3=(" << math::elem(view_matrix_, 3, 0) << "," << math::elem(view_matrix_, 3, 1) << "," << math::elem(view_matrix_, 3, 2) << ")"
                  << " Proj11=" << math::elem(proj_matrix_, 1, 1) << " Proj22=" << math::elem(proj_matrix_, 2, 2)
                  << std::endl;
        viewDiag++;
    }

}

// ============================================================================
// PCG Entity → RenderScene Sync (Phase 3c)
// ============================================================================

void StandardRenderPipeline::SyncEntitiesToRenderScene(RenderScene& scene, const math::v3* camera) {
    if (!forward_renderer_) return;
    if (static_entity_ids_.empty() && pcg_entity_ids_.empty()) return;

    // Keep one logical owner and stable primitive IDs across detail changes.
    // Each backing slot carries its own cluster component, material and BLAS.
    for (auto& [owner, model] : model_lods_) {
        u32 level = 0;
        if (camera && culling_pipeline_ && culling_pipeline_->GetConfig().enable_lod_selection &&
            game_entity::is_alive(game_entity::entity_id{owner})) {
            math::m4x4 world, inverse;
            transform::get_transform_matrices(game_entity::entity_id{owner}, world, inverse);
            const auto* policy = cluster::get(owner);
            const auto distance = rhi::math::Length(*camera - math::xyz(math::column(world, 3)));
            const auto threshold = distance * culling_pipeline_->GetConfig().lod_bias;
            while (level + 1 < model.levels.size() && model.levels[level + 1].distance <= threshold) ++level;
            if (policy && policy->forced_lod >= 0)
                level = std::min(u32(policy->forced_lod), u32(model.levels.size() - 1));
        }
        // Skinning writes the original vertex range. Keep its complete source
        // mesh until a new level can supply matching weights and remapping.
        const auto& base = model.levels.front().parts;
        if (level && std::any_of(base.begin(), base.end(), [&](const LodPart& part) {
                return forward_renderer_->GetMeshInfo(part.materialSlot)->mesh->HasSkinning();
            })) level = 0;
        if (level == model.selected && model.scene == scene.SceneIdentity()) continue;
        const auto& parts = model.levels[level].parts;
        const auto& children = mesh_parts_by_owner_.at(owner);
        for (size_t i = 0; i <= children.size(); ++i) {
            const auto eid = i ? children[i - 1] : owner;
            if (i >= parts.size()) {
                scene.RemoveProxy(eid);
                selected_parts_[eid] = {};
                continue;
            }
            auto& selected = selected_parts_[eid];
            selected = parts[i];
            if (i) selected.previous = i == 1 ? owner : children[i - 2];
            cluster::set_geometry(eid, selected.geometry);
        }
        model.selected = level;
        model.scene = scene.SceneIdentity();
    }

    // Lambda to sync a group of entity IDs
    auto syncGroup = [&](const std::vector<id::id_type>& ids,
                         const std::vector<u32>& slots) {
        for (size_t i = 0; i < ids.size(); i++) {
            id::id_type eid = ids[i];

            if (!game_entity::is_alive(game_entity::entity_id{eid})) {
                scene.RemoveProxy(eid);
                continue;
            }

            const LodPart* part = nullptr;
            if (!selected_parts_.empty()) {
                const auto it = selected_parts_.find(eid);
                if (it != selected_parts_.end()) {
                    part = &it->second;
                    if (part->geometry == id::invalid_id) continue;
                }
            }
            auto* meshInfo = forward_renderer_->GetMeshInfo(part ? part->materialSlot : slots[i]);
            if (!meshInfo || !meshInfo->mesh) continue;
            math::m4x4 world, inv_world;
            transform::get_transform_matrices(game_entity::entity_id{eid}, world, inv_world);

            // The cluster component belongs to the logical primitive, even
            // when a different primitive supplies the selected material slot.
            const auto meshId = part ? eid : meshInfo->mesh->GetEntityId();
            RenderProxy proxy = RenderProxy::Create(eid, meshId, meshInfo->gpuMaterialId);
            proxy.contentMeshId = part ? part->geometry : meshInfo->meshEntityId;
            proxy.UpdateTransform(world);

            game_entity::entity entity{game_entity::entity_id{eid}};
            if (entity.Has<component::Material>()) {
                auto mc = entity.Get<component::Material>();
                proxy.technique = material::get_technique(mc);
                proxy.roughness = material::get_roughness(mc);
                proxy.metallic  = material::get_metallic(mc);
                material::get_base_color(mc, proxy.base_color);
            }
            // Editor world-material path: entities with a successfully
            // registered compiled graph render through the generated shader.
            proxy.graphVariant = forward_renderer_->GetEntityGraphVariant(eid);

            scene.UpdateProxy(eid, proxy, part ? part->previous : id::invalid_id);
        }
    };

    syncGroup(static_entity_ids_, static_mesh_slot_indices_);
    syncGroup(pcg_entity_ids_, pcg_mesh_slot_indices_);
}

void StandardRenderPipeline::ReserveTransientMesh(id::id_type geometry, u32 slots) {
    if (!scene_snapshot_ || device_->GetPlatform() != rhi::RHIPlatform::Vulkan) return;
    // Diagnostic modes that force every cluster into a draw have no empty slots.
    const auto* force = std::getenv("PRIMAL_CULL_FORCEPASS");
    if (!nanite::GPUDrivenDrawPipeline::Get().IsBatchingEnabled() ||
        (force && *force == '1') || std::getenv("PRIMAL_SHADOW_NO_CULL")) slots = 0;
    scene_snapshot_->ReserveTransientMesh(geometry, slots);
    // Warm the same read-only BLAS as the moving geometry path. Reserved
    // meshes have no active instance and must stay out of the scene TLAS.
    if (slots && product_world_gi_ && RenderSceneSnapshot::TransientUpdatesEnabled() &&
        geometry != id::invalid_id && lumen::UseSurfaceTransport(device_->GetPlatform(), settings_.lumen)) {
        const auto mesh = content::get_rhi_mesh_id(geometry);
        const char* sah = std::getenv("PRIMAL_SC_SAH12");
        if (mesh != id::invalid_id)
            (void)content::get_rhi_mesh_blas(mesh, sah && std::strcmp(sah, "1") == 0);
    }
    if (forward_renderer_)
        forward_renderer_->ReserveTransientMeshes(geometry, RenderSceneSnapshot::TransientUpdatesEnabled() ? slots : 0);
}

id::id_type StandardRenderPipeline::RegisterMeshEntity(id::id_type geometry_content_id,
                                                         const id::id_type* texture_content_ids,
                                                         u32 texture_count,
                                                         const MeshMaterialTextures* bySlot) {
    if (!forward_renderer_ || geometry_content_id == id::invalid_id) return id::invalid_id;
    auto levels = content::get_mesh_levels(geometry_content_id);
    if (levels.empty()) return id::invalid_id;
    if (!product_world_gi_) levels.resize(1);
    const auto& parts = levels.front().parts;
    if (bySlot) {
        const auto slotCount = content::get_mesh_surface_binding(parts.front()).slotCount;
        for (const auto& level : levels) for (const auto part : level.parts) {
            if (!slotCount || content::get_mesh_surface_binding(part).slotCount != slotCount) {
                PRIMAL_LOG_STREAM(Error, "Render") << "Missing or ambiguous material key for geometry " << part;
                return id::invalid_id;
            }
        }
        for (const auto& [slot, ids] : *bySlot) {
            if (slot >= slotCount) {
                PRIMAL_LOG_STREAM(Error, "Render") << "Material slot " << slot << " outside mesh table of " << slotCount;
                return id::invalid_id;
            }
            for (auto texture : ids) {
                if (texture != id::invalid_id && content::get_rhi_texture_handle(texture) == rhi::handles::INVALID_RESOURCE)
                    return id::invalid_id;
            }
        }
    }
    auto registerPart = [&](id::id_type part) {
        if (bySlot) {
            const auto slot = content::get_mesh_surface_binding(part).slot;
            const auto it = bySlot->find(slot);
            if (it != bySlot->end()) return RegisterMeshPart(part, it->second.data(), 3, true);
        }
        return RegisterMeshPart(part, texture_content_ids, texture_count, false);
    };
    const auto owner = registerPart(parts.front());
    if (owner == id::invalid_id || (parts.size() == 1 && levels.size() == 1)) return owner;

    // One authored entity owns the model. Its other primitives inherit the same
    // world transform while keeping independent material slots and BLAS geometry.
    auto& children = mesh_parts_by_owner_[owner];
    ModelLods model;
    // Keep one physical forward slot per base primitive. Alternate levels borrow
    // its material binding and share their immutable geometry via the content ID.
    // Only a new material or a wider primitive layout needs a new slot.
    std::unordered_map<u64, u32> materialSlots;
    for (size_t level = 0; level < levels.size(); ++level) {
        const auto& source = levels[level];
        if (levels.size() > 1) model.levels.push_back({source.distance, {}});
        for (size_t i = 0; i < source.parts.size(); ++i) {
            const auto geometry = source.parts[i];
            u64 key = 0;
            if (levels.size() > 1) {
                const auto binding = content::get_mesh_surface_binding(geometry);
                key = (u64(binding.slot) << 1) | binding.hasTangentFrame;
            }
            const auto known = materialSlots.find(key);
            u32 slot = u32_invalid_id;
            if (level && i <= children.size() && known != materialSlots.end()) {
                slot = known->second;
            } else {
                auto part = owner;
                if (i || level) {
                    part = registerPart(geometry);
                    if (part == id::invalid_id) {
                        UnregisterMeshEntity(owner);
                        return id::invalid_id;
                    }
                    children.push_back(part);
                    if (!transform::set_parent(game_entity::entity_id{part}, game_entity::entity_id{owner}, false)) {
                        UnregisterMeshEntity(owner);
                        return id::invalid_id;
                    }
                }
                if (levels.size() > 1) {
                    slot = forward_renderer_->FindMeshSlot(part);
                    materialSlots.emplace(key, slot);
                }
            }
            if (levels.size() > 1) model.levels.back().parts.push_back({geometry, slot});
        }
    }
    if (!model.levels.empty()) {
        // Keep references through a camera cut until all older snapshots retire.
        auto& resources = nanite::NaniteResourceManager::Get();
        for (const auto& level : model.levels)
            for (const auto& part : level.parts) resources.AddGeometryRef(part.geometry);
        model_lods_.emplace(owner, std::move(model));
    }
    return owner;
}

id::id_type StandardRenderPipeline::RegisterMeshPart(id::id_type geometry_content_id,
                                                     const id::id_type* texture_content_ids,
                                                     u32 texture_count, bool requireTextures) {
    // Create ECS entity FIRST so we have a unique id to pass to
    // RegisterMeshResource. The mesh's entity_id is what mesh_id_to_index_
    // is keyed by — if multiple entities share the same geometry asset we
    // must NOT collide, so each entity gets its own mesh registration.
    transform::init_info tf{};
    tf.position[0] = 0.f; tf.position[1] = 0.f; tf.position[2] = 0.f;
    tf.rotation[0] = 0.f; tf.rotation[1] = 0.f;
    tf.rotation[2] = 0.f; tf.rotation[3] = 1.f;
    tf.scale[0] = 1.f; tf.scale[1] = 1.f; tf.scale[2] = 1.f;

    game_entity::entity_info info{};
    info.transform = &tf;

    id::id_type albedo_id = (texture_count > 0) ? texture_content_ids[0] : id::invalid_id;
    id::id_type normal_id = (texture_count > 1) ? texture_content_ids[1] : id::invalid_id;
    id::id_type orm_id    = (texture_count > 2) ? texture_content_ids[2] : id::invalid_id;
    material::init_info material_info{};
    material_info.albedo_texture = albedo_id;
    material_info.normal_texture = normal_id;
    material_info.orm_texture = orm_id;
    info.material = &material_info;

    // ECS removal must release the geometry reference even when registration
    // fails before this part has been attached to its owner.
    cluster::init_info cluster_info{};
    cluster_info.geometry_content_id = geometry_content_id;
    info.cluster = &cluster_info;

    game_entity::entity entity = game_entity::create(info);
    if (!entity.is_valid()) {
        return id::invalid_id;
    }
    const id::id_type eid = entity.get_id();

    u32 slot = forward_renderer_->RegisterMeshResource(
        geometry_content_id, albedo_id, normal_id, orm_id, eid);

    // [PassDebugView 排查] 编辑器材质接线：有 albedo 纹理的实体注册进
    // Nanite 材质数组（记录+层），实例表 materialID 随之生效 ——
    // 否则 pass 视图 albedo 只能显示白模。失败安全：返回 0 = 白模。
    // 纹理句柄取 forward 路径已解析的同一句柄，保证 off/albedo 两路一致。
    u32 gpu_material_id = 0;
    if (slot != (u32)-1) {
        auto& draw = nanite::GPUDrivenDrawPipeline::Get();
        bool hasTangentFrame = false;
        if (UsesWorldSurfaceMaterials()) {
            const auto binding = content::get_mesh_surface_binding(geometry_content_id);
            hasTangentFrame = requireTextures || binding.hasTangentFrame;
            gpu_material_id = draw.RegisterContentMaterial({albedo_id, normal_id, orm_id},
                                                          binding.surface, hasTangentFrame);
        } else if (texture_count) {
            gpu_material_id = draw.RegisterContentMaterial({albedo_id, normal_id, orm_id}, nullptr);
        }
        if (gpu_material_id == id::invalid_id || (requireTextures && !gpu_material_id)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Failed to bind material slot "
                << content::get_mesh_surface_binding(geometry_content_id).slot;
            forward_renderer_->UnregisterMeshResource(slot);
            game_entity::remove(game_entity::entity_id{eid});
            return id::invalid_id;
        }
        if (auto* mi = forward_renderer_->GetMeshInfoMutable(slot)) {
            mi->gpuMaterialId = gpu_material_id;
            mi->hasTangentFrame = hasTangentFrame;
        }
    }

    if (slot == (u32)-1) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[StandardRenderPipeline] RegisterMeshEntity: failed for geometry "
                  << geometry_content_id << std::endl;
        game_entity::remove(game_entity::entity_id{eid});
        return id::invalid_id;
    }

    static_entity_ids_.push_back(eid);
    static_mesh_slot_indices_.push_back(slot);

    return eid;
}

bool StandardRenderPipeline::UpdateMeshEntityTextures(id::id_type eid, const id::id_type textureIds[3]) {
    if (!forward_renderer_) return false;
    // The batch counts owners. A rejected owner must keep its previous bindings
    // on every primitive, including the Forward descriptors and the ECS.
    struct Part {
        game_entity::entity entity;
        u32 slot;
        u32 material;
    };
    const auto group = mesh_parts_by_owner_.find(eid);
    std::vector<Part> parts;
    parts.reserve(group == mesh_parts_by_owner_.end() ? 1 : 1 + group->second.size());
    auto collect = [&](id::id_type id) {
        game_entity::entity entity{game_entity::entity_id{id}};
        if (!game_entity::entity_exists(entity.get_id()) || !entity.Has<component::Material>()) return false;
        const auto slot = forward_renderer_->FindMeshSlot(id);
        if (slot == u32_invalid_id) return false;
        parts.push_back({entity, slot, 0});
        return true;
    };
    if (!collect(eid)) return false;
    if (group != mesh_parts_by_owner_.end())
        for (auto child : group->second)
            if (!collect(child)) return false;

    auto& draw = nanite::GPUDrivenDrawPipeline::Get();
    const std::array textures{textureIds[0], textureIds[1], textureIds[2]};
    const bool textured = textures != std::array{id::invalid_id, id::invalid_id, id::invalid_id};
    if (draw.IsInitialized()) {
        for (auto& part : parts) {
            const auto* info = forward_renderer_->GetMeshInfo(part.slot);
            auto surface = UsesWorldSurfaceMaterials() ? content::get_mesh_surface(info->meshEntityId) : nullptr;
            const bool needsMaterial = textured || surface;
            part.material = draw.RegisterContentMaterial(textures, std::move(surface), info->hasTangentFrame);
            if (part.material == id::invalid_id || (!part.material && needsMaterial)) return false;
        }
    }
    for (auto& part : parts) {
        forward_renderer_->ReplaceMeshTexturesAtSlot(part.slot, textureIds, part.material);
        auto mat = part.entity.Get<component::Material>();
        mat.set_albedo_texture(textureIds[0]);
        mat.set_normal_texture(textureIds[1]);
        mat.set_orm_texture(textureIds[2]);
    }
    if (scene_snapshot_) scene_snapshot_->MarkFullRebuild();
    return true;
}

std::vector<ray_geometry::InstanceInput> StandardRenderPipeline::CollectPlayGeometry(std::span<const id::id_type> meshes) {
    std::unordered_set<id::id_type> pending(meshes.begin(), meshes.end());
    for (auto owner : meshes) {
        if (auto parts = mesh_parts_by_owner_.find(owner); parts != mesh_parts_by_owner_.end()) {
            // Collision stays at full detail even when a distant view uses a coarser mesh.
            const auto lod = model_lods_.find(owner);
            const size_t count = lod == model_lods_.end() ? parts->second.size()
                                                         : lod->second.levels.front().parts.size() - 1;
            pending.insert(parts->second.begin(), parts->second.begin() + count);
        }
    }
    std::vector<ray_geometry::InstanceInput> colliders;
    colliders.reserve(pending.size());
    // Use the original slots without changing the active render view.
    const auto collect = [&](const auto& ids, const auto& slots) {
        for (size_t i = 0; i < ids.size(); ++i) {
            const game_entity::entity_id entity{ids[i]};
            if (!pending.contains(ids[i]) || !game_entity::is_alive(entity)) continue;
            const auto* info = forward_renderer_->GetMeshInfo(slots[i]);
            if (!info || !info->mesh) continue;
            math::m4x4 world, inverse;
            transform::get_transform_matrices(entity, world, inverse);
            const auto geometry = content::get_rhi_mesh_id(info->meshEntityId);
            colliders.push_back({content::get_rhi_mesh_blas(geometry), world, static_cast<u32>(colliders.size())});
            pending.erase(ids[i]);
        }
    };
    collect(static_entity_ids_, static_mesh_slot_indices_);
    collect(pcg_entity_ids_, pcg_mesh_slot_indices_);
    if (!pending.empty()) return {}; // Never publish a partial floor or wall.
    return colliders;
}

bool StandardRenderPipeline::SetPlayCameraCollision(const id::id_type* meshes, u32 count, bool cache) {
    if (!count) {
        play_camera_collision_.reset();
        return true;
    }
    auto colliders = CollectPlayGeometry({meshes, count});
    if (colliders.empty()) return false;
    auto collision = std::make_shared<ray_geometry::SceneBVH>();
    if (cache) {
        // Bound editor churn to four files. A slot collision costs a rebuild,
        // since the reader still checks the complete geometry and pose key.
        const u64 key = ray_geometry::SceneSourceDigest(colliders);
        const auto slot = (key ^ (key >> 32)) % 4;
        const auto path = ray_geometry::GeometryCacheDirectory() / "play" /
                          ("camera-" + std::to_string(slot) + ".tlas");
        const bool loaded = key && ray_geometry::LoadSceneBVH(path, key, *collision);
        if (!loaded) {
            if (!collision->Build(colliders)) return false;
            if (key) ray_geometry::SaveSceneBVH(path, *collision, key);
        }
        PRIMAL_LOG_STREAM(Info, "Render") << "[PlayCollision] camera cached=" << loaded
                                           << " instances=" << colliders.size();
    } else if (!collision->Build(colliders)) return false;
    play_camera_collision_ = std::move(collision);
    return true;
}

float StandardRenderPipeline::TracePlayCameraCollision(const float* origin, const float* direction, float distance) const {
    ray_geometry::Hit hit;
    if (play_camera_collision_ &&
        ray_geometry::Trace(*play_camera_collision_, origin, direction, 0.01f, distance, hit) == 1)
        return hit.t;
    return distance;
}

void StandardRenderPipeline::UnregisterMeshEntity(id::id_type entity_id) {
    if (auto model = model_lods_.extract(entity_id); !model.empty()) {
        auto& resources = nanite::NaniteResourceManager::Get();
        for (const auto& level : model.mapped().levels)
            for (const auto& part : level.parts) resources.ReleaseGeometryRef(part.geometry);
    }
    selected_parts_.erase(entity_id);
    if (auto group = mesh_parts_by_owner_.extract(entity_id); !group.empty())
        for (auto child : group.mapped()) UnregisterMeshEntity(child);
    if (forward_renderer_) forward_renderer_->ClearEntityGraphMaterial(entity_id);

    // Find and remove from static entity lists
    for (size_t i = 0; i < static_entity_ids_.size(); i++) {
        if (static_entity_ids_[i] == entity_id) {
            GetCurrentScene()->RemoveProxy(entity_id);
            forward_renderer_->UnregisterMeshResource(static_mesh_slot_indices_[i]);

            // Swap with last and pop
            static_entity_ids_[i] = static_entity_ids_.back();
            static_entity_ids_.pop_back();
            static_mesh_slot_indices_[i] = static_mesh_slot_indices_.back();
            static_mesh_slot_indices_.pop_back();

            game_entity::entity e{game_entity::entity_id{entity_id}};
            if (e.is_valid()) game_entity::remove(e.get_id());
            return;
        }
    }
}

// ============================================================================
// Light Entity Registration (Path B C ABI support)
// ============================================================================
// REVISED contract: info.entity_id is IGNORED. Pipeline creates a new ECS
// entity internally with Transform + Light components. LightSyncSystem reads
// from Light component (via LightComponent setters) and position from the
// Transform world matrix. Returns new entity_id or invalid_id on failure.

id::id_type StandardRenderPipeline::RegisterLightEntity(const light_init_info& info) {
    // Create identity transform for the light entity.
    transform::init_info tf{};
    tf.position[0] = 0.f; tf.position[1] = 0.f; tf.position[2] = 0.f;
    tf.rotation[0] = 0.f; tf.rotation[1] = 0.f;
    tf.rotation[2] = 0.f; tf.rotation[3] = 1.f;  // identity quaternion
    tf.scale[0] = 1.f; tf.scale[1] = 1.f; tf.scale[2] = 1.f;

    // Map graphics::light_init_info → light::init_info (component).
    prism::light::init_info linfo{};
    linfo.light_set_key = info.light_set_key;
    linfo.type = info.type;
    linfo.intensity = info.intensity;
    linfo.color = info.color;
    linfo.is_enabled = info.is_enabled;
    // Pull type-specific params from the union.
    if (info.type == graphics::light::point) {
        linfo.attenuation = info.point_param.attenuation;
        linfo.range = info.point_param.range;
    } else if (info.type == graphics::light::spot) {
        linfo.attenuation = info.spot_param.attenuation;
        linfo.range = info.spot_param.range;
        linfo.umbra = info.spot_param.umbra;
        linfo.penumbra = info.spot_param.penumbra;
    }

    // Create entity with Transform + Light components.
    game_entity::entity_info einfo{};
    einfo.transform = &tf;
    einfo.light = &linfo;

    game_entity::entity ent = game_entity::create(einfo);
    if (!ent.is_valid()) return id::invalid_id;

    return ent.get_id();
}

void StandardRenderPipeline::UnregisterLightEntity(id::id_type entity_id) {
    if (entity_id == id::invalid_id) return;
    game_entity::entity_id eid{ entity_id };
    if (!game_entity::is_alive(eid)) return;
    game_entity::remove(eid);
}

bool StandardRenderPipeline::UpdateLightEntity(id::id_type entity_id, const light_init_info& info) {
    if (entity_id == id::invalid_id) return false;
    game_entity::entity_id eid{ entity_id };
    if (!game_entity::is_alive(eid)) return false;
    component_mask mask = game_entity::get_component_mask(eid);
    if ((mask & bit_mask(component_bit::Light)) == 0) return false;

    // Route through Light component setters (EngineAPI/LightComponent.h).
    prism::light::component lc{ prism::light::light_component_id{ entity_id } };
    if (!lc.is_valid()) return false;

    lc.set_color(info.color);
    lc.set_intensity(info.intensity);
    lc.set_enabled(info.is_enabled);
    lc.set_light_type(info.type);

    // Type-specific params — ALWAYS set every field based on info.type so that
    // type changes (e.g. spot → directional) clear stale state from the
    // type-erased SoA backing store. LightSyncSystem reads range/umbra/penumbra/
    // attenuation unconditionally, so leftover spot cone angles on a directional
    // light would otherwise feed garbage into RenderLight.
    // Defaults mirror light::create() initial SoA values (Light.cpp:30-33):
    //   attenuation = {1,0,0}, range = 10, umbra/penumbra = 0.
    if (info.type == graphics::light::directional) {
        lc.set_attenuation(math::v3{1.0f, 0.0f, 0.0f});
        lc.set_range(10.0f);
        lc.set_cone_angles(0.0f, 0.0f);
    } else if (info.type == graphics::light::point) {
        lc.set_attenuation(info.point_param.attenuation);
        lc.set_range(info.point_param.range);
        lc.set_cone_angles(0.0f, 0.0f);  // point lights have no cone
    } else if (info.type == graphics::light::spot) {
        lc.set_attenuation(info.spot_param.attenuation);
        lc.set_range(info.spot_param.range);
        lc.set_cone_angles(info.spot_param.umbra, info.spot_param.penumbra);
    }

    return true;
}

// ============================================================================
// Build Render Graph
// ============================================================================

// B11 (2026-09-11) 探针辐射度供给：DDGI finalize 的 prev-screen 档（binding 8）
// 改读上一帧 Fusion HDR 输出（含 GI 的完整 Lo）。旧绑定 DeferredLighting 输出
// 只有 ×50 直射（IBL_INTENSITY=0）——射线命中屏幕内阴影面时供给 ≈0，fallback
// materialBounce≈0.1×albedo 比物理阴影墙辐射低 ~30×，室内探针能量只剩逃逸
// 天空档 + fusion floor 三个漏光代理在撑，color bleeding 也随供给链断在半路。
// 上一帧槽 (cbIdx+2)%3 GPU-complete（三缓冲，与 DDGI irradiance history 同
// 惯例）；本帧 Fusion 在 RG 中位于 DDGI 之后且写的是 cbIdx 槽，读写异槽无环。
// 门控：Vulkan（Metal 的 fusion 上游单位制另案审计）；frameCount_≥8 避开
// 未初始化槽（Vulkan heap 纹理非零初始化，见 SurfaceCacheLightEval 的
// prev_light sanitize 注释）；fusion 需真实在管线中；Phase 2a 起默认断开，
// PRIMAL_PROBE_FUSED_SUPPLY=1 回接（A/B 门，语义已反转）。
rendergraph::RGResourceHandle StandardRenderPipeline::MakeProbeRadianceSource(
    rendergraph::RenderGraph& graph, u32 cbIdx) {
    // GI 能量所有权修复 Phase 2a（审计 P1）: E4 边（FusionIndirect→DDGI）
    // 默认断开——语义反转，env =1 才回接（A/B 保留）。理由：Fusion 输出含
    // DDGI(t−2) 的 gather 回波，回灌探针场 = 层级自反馈（E1/E2/E3 携带的
    // 能量两帧后经屏幕再入账），稳态偏亮且无法归因；既有稳定手段保证收敛
    // 但不保证能量归属唯一。断边后 bounce 由 SC（E2 逐射线采样 + E6 自反弹）
    // 与 DDGI 自身多反弹承担——观测窗若能量塌陷，禁止加 gain 回接，按
    // 修复计划 §2b 修供给归属后复测。
    static const bool fusedSupply = [] {
        const char* e = std::getenv("PRIMAL_PROBE_FUSED_SUPPLY");
        return e && std::atoi(e) != 0;
    }();
    if (!fusedSupply || !fusion_module_ || frameCount_ < 8 || camera_cut_this_frame_) return {};
    if (!device_ || device_->GetPlatform() != rhi::RHIPlatform::Vulkan) return {};
    if (!(settings_.quality.enable_ssgi || settings_.quality.enable_ssr ||
          settings_.quality.enable_screen_probes) || !lumen::GIDebug().fusion) {
        return {};
    }
    // GI 能量根治方案 Phase 2.3（R4/B11）: 探针供给改回灌 **FusionIndirect 的
    // pre-gain GI 缓冲**——不再回灌含直射与融合增益的最终 Fusion HDR。
    // giIndirectGain 永久移出回路：未来任何显示增益调整都不会被 B11 回灌
    // 再放大（旧的"含 ×3 增益的融合结果回喂探针"是整体偏亮放大器）。
    // 直射供给由 SC 卡片（带 PCSS 可见性）负责，prev-screen 分支的过亮
    // 惩罚（Phase 1.4）继续兜住残余热点。PRIMAL_PROBE_FUSED_SUPPLY=0 仍可
    // 断电回退到直射-only 供给。
    // Phase 1d: 读槽 = DDGISlotMap.h previousIndex(frameCount_)（原
    // (cbIdx+2)%3 裸算随 cbIdx 时钟一并废除）。
    const ResourceHandle tex = fusion_module_->GetIndirectOutput(static_cast<u32>(frameCount_));
    if (tex == handles::INVALID_RESOURCE) return {};
    return graph.ImportResource("PrevFrameColor_GIIndirect", tex);
}

// ============================================================================
// Pass Debug View 源解析
// ============================================================================

bool StandardRenderPipeline::ResolvePassDebugViewSource(
    RenderGraph& graph, u32 cbIdx,
    const DeferredLightingOutputs& deferredOut,
    const FusionOutputs& fusionOut, bool gi_available,
    rendergraph::RGResourceHandle& out_source,
    rendergraph::RGResourceHandle& out_id,
    rendergraph::RGResourceHandle& out_depth,
    rhi::ResourceHandle& out_instances,
    rhi::ResourceHandle& out_aux_buffer,
    u32& out_aux_count) {
    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
    // 副输入（所有视图静态引用）：GBuffer 深度 + 可见性缓冲 + 实例表
    // storage buffer。缺失视为不可用。
    if (!gpuDraw.IsInitialized()) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[PassDebugView] unavailable: gpuDraw not initialized" << std::endl;
        return false;
    }
    const ResourceHandle depth = gpuDraw.GetGBufferDepthSampleable();
    const ResourceHandle visBuf = gpuDraw.GetVisibilityBuffer();
    const ResourceHandle instanceBuffer = gpuDraw.GetGlobalInstanceDataBuffer();
    // depth/vis 是着色器静态引用的硬要求；实例表 允许缺席（流式场景
    // 可能暂缺）——模块用哑缓冲兜底，ClusterID/MeshID 视图退化为偏红提示。
    if (depth == handles::INVALID_RESOURCE || visBuf == handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[PassDebugView] unavailable: side input invalid (depth="
            << (depth == handles::INVALID_RESOURCE ? 0 : 1)
            << " vis=" << (visBuf == handles::INVALID_RESOURCE ? 0 : 1) << ")" << std::endl;
        return false;
    }
    out_depth = graph.ImportResource("PassDebug_GBufferDepth", depth);
    out_id = graph.ImportResource("PassDebug_VisibilityBuffer", visBuf);
    out_instances = instanceBuffer;

    const auto view = static_cast<PassDebugView>(debug_view_);
    if (strict_debug_capture_) {
        // Persistent textures can outlive the pass that populated them.
        if (view == PassDebugView::GIIndirect && !settings_.quality.enable_ddgi && !settings_.quality.enable_ssgi)
            return false;
        if (view == PassDebugView::SSAO && !NeedsScreenSpaceAO()) return false;
        const bool sc_view = view == PassDebugView::SCLightingAtlas || view == PassDebugView::SCAlbedoAtlas ||
            view == PassDebugView::SCNormalAtlas || view == PassDebugView::SCDepthAtlas ||
            view == PassDebugView::SCEmissive || view == PassDebugView::SCShadowVis ||
            view == PassDebugView::SCIndirect || view == PassDebugView::SCTileRadiance ||
            view == PassDebugView::SCTileAux;
        if (sc_view && !sc_pass_available_this_frame_) return false;
        // Strict editor captures use RWCB, where the draw has already recorded.
        if (view >= PassDebugView::Visibility && view <= PassDebugView::MeshID) {
            if (!recorded_nanite_draw_ || gpuDraw.GetResults().visibility_buffer != visBuf) return false;
            if (view != PassDebugView::Visibility && instanceBuffer == handles::INVALID_RESOURCE) return false;
        }
    }
    switch (view) {
        case PassDebugView::Albedo:
            out_source = graph.ImportResource("PassDebug_GBufferAlbedo", gpuDraw.GetGBufferAlbedo());
            break;
        case PassDebugView::Normal:
            out_source = graph.ImportResource("PassDebug_GBufferNormal", gpuDraw.GetGBufferNormal());
            break;
        case PassDebugView::ORM:
            out_source = graph.ImportResource("PassDebug_GBufferORM", gpuDraw.GetGBufferORM());
            break;
        case PassDebugView::Depth:
            out_source = out_depth;  // 深度视图：源 = 副输入深度
            break;
        case PassDebugView::Velocity:
            out_source = graph.ImportResource("PassDebug_GBufferVelocity", gpuDraw.GetGBufferVelocity());
            break;
        case PassDebugView::Visibility:
        case PassDebugView::MeshletID:
        case PassDebugView::ClusterID:
        case PassDebugView::MeshID:
            // ID 数据走 uint 槽（binding 5）；float 槽（binding 0）静态引用
            // 要求 FLOAT 组件类型，绑 albedo 作合法占位（ID 分支不采样它）。
            out_source = graph.ImportResource("PassDebug_GBufferAlbedo", gpuDraw.GetGBufferAlbedo());
            break;
        case PassDebugView::SSAO:
            if (screen_space_ao_suspended_ || !ssao_pass_ || !ssao_pass_->IsInitialized() ||
                ssao_pass_->GetFilterTexture() == handles::INVALID_RESOURCE) return false;
            out_source = graph.ImportResource("PassDebug_LumenSSAO", ssao_pass_->GetFilterTexture());
            break;
        case PassDebugView::DeferredLighting:
            if (!deferredOut.deferred_output_rg.IsValid()) return false;
            out_source = deferredOut.deferred_output_rg;
            break;
        case PassDebugView::GIIndirect:
            if (!gi_available || !fusionOut.indirect_rg.IsValid()) return false;
            out_source = fusionOut.indirect_rg;
            break;
        case PassDebugView::SPGI:
            if (!screen_probe_pass_ || !screen_probe_pass_->IsInitialized() ||
                screen_probe_pass_->GetFilteredOutputTexture() == handles::INVALID_RESOURCE) return false;
            out_source = graph.ImportResource("PassDebug_SPGI", screen_probe_pass_->GetFilteredOutputTexture());
            break;
        case PassDebugView::SCLightingAtlas: {
            if (!surface_cache_pass_ || !surface_cache_pass_->IsInitialized()) return false;
            // Surface Cache rotates persistent atlases from the absolute
            // frame clock (DDGISlotMap), not the swapchain callback slot.
            // Keep the debug view on the same clock as the producer so a
            // swapchain/frame-count phase difference cannot show another slot.
            const auto scView = surface_cache_pass_->GetCacheView(
                static_cast<u32>(frameCount_));
            if (scView.lighting_atlas == handles::INVALID_RESOURCE) return false;
            out_source = graph.ImportResource("PassDebug_SCLightingAtlas", scView.lighting_atlas);
            break;
        }
        // [F3-V1 2026-09-20] SC 三 atlas 视图（accessor 已存在，纯增量接线）。
        case PassDebugView::SCAlbedoAtlas: {
            if (!surface_cache_pass_ || !surface_cache_pass_->IsInitialized()) return false;
            const ResourceHandle tex = surface_cache_pass_->GetAlbedoAtlas();
            if (tex == handles::INVALID_RESOURCE) return false;
            out_source = graph.ImportResource("PassDebug_SCAlbedoAtlas", tex);
            break;
        }
        case PassDebugView::SCNormalAtlas: {
            if (!surface_cache_pass_ || !surface_cache_pass_->IsInitialized()) return false;
            const ResourceHandle tex = surface_cache_pass_->GetNormalAtlas();
            if (tex == handles::INVALID_RESOURCE) return false;
            out_source = graph.ImportResource("PassDebug_SCNormalAtlas", tex);
            break;
        }
        case PassDebugView::SCDepthAtlas: {
            if (!surface_cache_pass_ || !surface_cache_pass_->IsInitialized()) return false;
            const ResourceHandle tex = surface_cache_pass_->GetDepthAtlas();
            if (tex == handles::INVALID_RESOURCE) return false;
            out_source = graph.ImportResource("PassDebug_SCDepthAtlas", tex);
            break;
        }
        // [F3-V2 2026-09-20] SPGI 降噪前原始 gather 输出（诊断 denoise 归因）。
        case PassDebugView::SPGIRaw: {
            if (!screen_probe_pass_ || !screen_probe_pass_->IsInitialized() ||
                screen_probe_pass_->GetOutputTexture() == handles::INVALID_RESOURCE) return false;
            out_source = graph.ImportResource("PassDebug_SPGIRaw", screen_probe_pass_->GetOutputTexture());
            break;
        }
        // [F3 扩展 2026-09-20] SC 剩余存储全可视化。
        case PassDebugView::SCEmissive: {
            if (!surface_cache_pass_ || !surface_cache_pass_->IsInitialized()) return false;
            // World card capture only binds the emissive attachment for surface materials.
            // A cleared atlas alone is not evidence that this channel was produced.
            if (strict_debug_capture_ && surface_cache_pass_->UsesWorldLights() &&
                surface_cache_pass_->IsCardViewEnabled() && !gpuDraw.HasWorldSurfaceMaterials())
                return false;
            const ResourceHandle tex = surface_cache_pass_->GetEmissiveAtlas();
            if (tex == handles::INVALID_RESOURCE) return false;
            out_source = graph.ImportResource("PassDebug_SCEmissive", tex);
            break;
        }
        case PassDebugView::SCShadowVis: {
            // 数据源是 buffer（binding 6），float 槽照 ID 类视图惯例绑 albedo 占位。
            if (!surface_cache_pass_ || !surface_cache_pass_->IsInitialized()) return false;
            out_aux_buffer = surface_cache_pass_->GetShadowVisibilityBuffer();
            out_aux_count = surface_cache_pass_->GetAtlasSize();
            if (out_aux_buffer == handles::INVALID_RESOURCE || out_aux_count == 0) return false;
            out_source = graph.ImportResource("PassDebug_GBufferAlbedo", gpuDraw.GetGBufferAlbedo());
            break;
        }
        case PassDebugView::SCIndirect: {
            p1_debug_slot_ = -1;
            if (!surface_cache_pass_ || !surface_cache_pass_->IsInitialized()) return false;
            // 槽位时钟必须与写入侧一致（DDGISlotMap frame%3）——cbIdx 是
            // swapchain 槽时钟，与 GI 三缓冲时钟无同步不变量（Phase 1d
            // 审计结论①）。用 cbIdx 会让视图轮显三个年龄不同的槽。
            const ResourceHandle tex =
                surface_cache_pass_->GetIndirectOutTexture(static_cast<u32>(frameCount_));
            if (tex == handles::INVALID_RESOURCE) return false;
            recorded_surface_cache_ = true;
            out_source = graph.ImportResource("PassDebug_SCIndirect", tex);
            if (out_source.IsValid()) p1_debug_slot_ = int(lumen::DDGISlotsForFrame(static_cast<u32>(frameCount_)).writeIndex);
            break;
        }
        case PassDebugView::SCTileRadiance: {
            p1_debug_slot_ = -1;
            if (!surface_cache_pass_ || !surface_cache_pass_->IsInitialized()) return false;
            const ResourceHandle tex =
                surface_cache_pass_->GetTileRadianceTexture(static_cast<u32>(frameCount_));
            if (tex == handles::INVALID_RESOURCE) return false;
            recorded_surface_cache_ = true;
            out_source = graph.ImportResource("PassDebug_SCTileRadiance", tex);
            if (out_source.IsValid()) p1_debug_slot_ = int(lumen::DDGISlotsForFrame(static_cast<u32>(frameCount_)).writeIndex);
            break;
        }
        case PassDebugView::SCTileAux: {
            p1_debug_slot_ = -1;
            if (!surface_cache_pass_ || !surface_cache_pass_->IsInitialized()) return false;
            const ResourceHandle tex = surface_cache_pass_->GetTileAuxTexture();
            if (tex == handles::INVALID_RESOURCE) return false;
            recorded_surface_cache_ = true;
            out_source = graph.ImportResource("PassDebug_SCTileAux", tex);
            if (out_source.IsValid()) p1_debug_slot_ = 3;
            break;
        }
        default:
            return false;
    }
    return out_source.IsValid();
}

bool StandardRenderPipeline::CanTraceScreenReflections() const {
    if (!settings_.quality.enable_ssr || !hzb_system_ || !frameCount_) return false;
    // A viewport change can precede recreation of the full-resolution inputs.
    // A skipped frame also breaks the consecutive-frame SSR history chain.
    const auto size = hzb_system_->GetMipDimensions(0);
    u32 width{}, height{};
    return size.x == render_width_ && size.y == render_height_ &&
           device_->GetTextureSize(nanite::GPUDrivenDrawPipeline::Get().GetGBufferDepthSampleable(),
                                   width, height) &&
           width == render_width_ && height == render_height_;
}

void StandardRenderPipeline::ResizeSSAOForGBuffer(RenderGraph& graph, ResourceHandle normal,
                                                        ResourceHandle depth) {
    if (!ssao_pass_ || !ssao_pass_->IsTransientRequested() || !NeedsScreenSpaceAO()) return;
    if (render_width_ < 2 || render_height_ < 2) {
        ssao_pass_->Resize(graph, render_width_, render_height_);
        return;
    }
    u32 normalWidth{}, normalHeight{}, depthWidth{}, depthHeight{};
    if (!device_->GetTextureSize(normal, normalWidth, normalHeight) ||
        !device_->GetTextureSize(depth, depthWidth, depthHeight) ||
        normalWidth != render_width_ || normalHeight != render_height_ ||
        depthWidth != normalWidth || depthHeight != normalHeight) return;
    ssao_pass_->Resize(graph, normalWidth, normalHeight);
}

bool StandardRenderPipeline::BuildRenderGraph(ResourceHandle backBuffer, u32 cbIdx, bool batchesRecorded,
                                               PointCellBuild& pointBuild, bool reuseNanite) {
    sc_pass_available_this_frame_ = false;
    auto& graph = *renderGraph_;
    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
    // T1.2 (C3): the HZB texture's single RG identity, imported by the
    // HZBBuild pass below and reused by SSGI/SSR/SPGI imports.
    RGResourceHandle hzbRG{};

    // ======================================================================
    // GI 能量所有权修复 Phase 5b（P5，Vulkan 领先）: GBuffer 进 RG——
    // 单一规范身份（producer identity），NaniteSceneRender 以 Write 声明
    // 产出，下游 SC capture/GIGather/SPGI/SSR/Fusion 全部复用本身份，
    // 不再各自 ImportResource 造第二身份。消除的旧模式：~12 处
    // "GBuffer*_XXX" 重复导入让 RG 看不到跨消费者依赖，逼出
    // SurfaceCachePass 里的手工 GBuffer no-op barrier（本阶段删除）。
    // ======================================================================
    // env 回滚开关（Phase 5b 二分用）：PRIMAL_GBUFFER_RG=0 → 旧 per-site 导入。
    const bool gbufferInRG = device_ &&
                             (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                              device_->GetPlatform() == rhi::RHIPlatform::D3D12) &&
                             [](const char* e) { return !(e && e[0] == '0'); }(std::getenv("PRIMAL_GBUFFER_RG"));
    RGResourceHandle gbufferDepthRG{}, gbufferAlbedoRG{}, gbufferNormalRG{}, gbufferOrmRG{}, surfaceEmissionRG{};
    if (gbufferInRG) {
        gbufferDepthRG = graph.ImportResource("GBufferDepth", gpuDraw.GetGBufferDepthSampleable());
        gbufferAlbedoRG = graph.ImportResource("GBufferAlbedo", gpuDraw.GetGBufferAlbedo());
        gbufferNormalRG = graph.ImportResource("GBufferNormal", gpuDraw.GetGBufferNormal());
        if (gpuDraw.GetSurfaceEmission() != handles::INVALID_RESOURCE)
            surfaceEmissionRG = graph.ImportResource("WorldSurfaceEmission", gpuDraw.GetSurfaceEmission());
        gbufferOrmRG = graph.ImportResource("GBufferORM", gpuDraw.GetGBufferORM());
    }

    // A13/T0.11: on a viewport size change, drop all screen-space history
    // before this frame records — TAA re-inits from the current frame instead
    // of blending a different-size history (black/mixed-frame regression),
    // SPGI drops its probe temporal accumulator.
    if (viewport_size_changed_) {
        viewport_size_changed_ = false;
        PostProcess::ResetTAAHistory();
        ResetScreenSpaceGIHistory();
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[Pipeline] Viewport resized to " << render_width_ << "x" << render_height_
            << " — screen-space history reset." << std::endl;
    }

    AdvanceGIBudgets();
    RefreshLightingHistory();

    // NOTE: GBuffer and culling buffers are NOT tracked through the render graph.
    // Matching TestNaniteStreamingPipeline's approach: each downstream pass imports
    // GBuffer textures under UNIQUE names so the RG sees them as unrelated resources.
    // Metal's implicit encoder boundary synchronization handles all transitions.
    // Tracking shared resources through the RG causes incorrect barrier insertion
    // that conflicts with the GPU draw pipeline's internal encoder management.

    // ========================================================================
    // Step 1: Nanite GBuffer + Shadow Culling + Raster (as render graph passes)
    // ========================================================================

    struct NanitePassData {
        nanite::GPUCullingPipeline* culling_pipeline;
        nanite::NaniteStreamingManager* streaming_manager;
        RenderSceneSnapshot* scene_snapshot;
        math::m4x4 view_matrix;
        math::m4x4 proj_matrix;
        u32 buffer_index;
        u64 frame_count;
        nanite::CullingResults culling_results;
    };

    // Pass 1a: HZB + Culling
    if (!batchesRecorded && culling_pipeline_ && scene_snapshot_ && gpuDraw.IsInitialized()) {
        graph.AddPass<NanitePassData>(
            "NaniteCulling",
            RGPassType::Compute,
            [&](NanitePassData& data, RenderGraphBuilder& builder) {
                builder.SideEffect();
                data.culling_pipeline = culling_pipeline_;
                data.streaming_manager = streaming_manager_;
                data.scene_snapshot = scene_snapshot_.get();
                data.view_matrix = view_matrix_;
                data.proj_matrix = proj_matrix_;
                data.buffer_index = cbIdx;
                data.frame_count = frameCount_;
            },
            [this](const NanitePassData& data, RenderGraphContext& ctx) {
                auto* cmd = ctx.cmdBuffer;

                const auto jitter = nanite::GPUDrivenDrawPipeline::Get().RasterJitterNDC(
                    static_cast<u32>(data.frame_count), jitter_sample_offset_);
                const bool ok = batch_main_view_
                    ? data.culling_pipeline->ExecuteBatched(cmd, *data.scene_snapshot, data.view_matrix,
                                                          data.proj_matrix, data.buffer_index, jitter)
                    : data.culling_pipeline->Execute(cmd, *data.scene_snapshot, data.view_matrix,
                                                   data.proj_matrix, data.streaming_manager, data.buffer_index, jitter);
                if (!ok) ctx.Fail();
            }
        );

    }

    if (culling_pipeline_ && scene_snapshot_ && gpuDraw.IsInitialized()) {
        // Pass 1b: GPU Draw — declare Read on culling buffers to force a
        // Compute→Graphics barrier, and Write on GBuffer textures for downstream passes.
        // Phase 5b: GBuffer Write 声明实际落地（Vulkan）——下游全部经
        // producer identity 读取，RG 插入 Write→Read 转换，SC 手工 barrier
        // 随之删除。Metal 依赖 encoder 边界语义，暂不声明（parity 矩阵另案）。
        const auto declareNaniteTargets = [&](RenderGraphBuilder& builder) {
            if (gbufferDepthRG.IsValid()) builder.Write(gbufferDepthRG, ResourceState::ShaderResource);
            // Vulkan retains COLOR_ATTACHMENT_OPTIMAL after the Nanite raster.
            const auto colorState = device_->GetPlatform() == rhi::RHIPlatform::Vulkan
                ? ResourceState::RenderTarget : ResourceState::ShaderResource;
            if (gbufferAlbedoRG.IsValid()) builder.Write(gbufferAlbedoRG, colorState);
            if (gbufferNormalRG.IsValid()) builder.Write(gbufferNormalRG, colorState);
            if (gbufferOrmRG.IsValid()) builder.Write(gbufferOrmRG, colorState);
            if (surfaceEmissionRG.IsValid()) builder.Write(surfaceEmissionRG, colorState);
        };
        graph.AddPass<NanitePassData>(
            "NaniteSceneRender",
            RGPassType::Graphics,
            [&](NanitePassData& data, RenderGraphBuilder& builder) {
                builder.SideEffect();
                declareNaniteTargets(builder);
                data.culling_pipeline = culling_pipeline_;
                data.streaming_manager = streaming_manager_;
                data.scene_snapshot = scene_snapshot_.get();
                data.view_matrix = view_matrix_;
                data.proj_matrix = proj_matrix_;
                data.buffer_index = cbIdx;
                data.frame_count = frameCount_;
            },
            [this](const NanitePassData& data, RenderGraphContext& ctx) {
                auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
                auto* cmd = ctx.cmdBuffer;
                if (!gpuDraw.IsInitialized() || !data.scene_snapshot) {
                    ctx.Fail();
                    return;
                }

                // A7: forward the editor view mode (0=shaded, 1=wireframe).
                gpuDraw.SetViewMode(view_mode_);

                auto cullingResults = data.culling_pipeline
                    ? data.culling_pipeline->GetResults()
                    : nanite::CullingResults{};

                if (!gpuDraw.Execute(cmd, *data.scene_snapshot, data.view_matrix, data.proj_matrix,
                                     cullingResults, static_cast<u32>(data.frame_count), data.buffer_index,
                                     meshlet_page_draw_ ? data.streaming_manager : nullptr, jitter_sample_offset_,
                                     RequiresNaniteVisibility())) {
                    ctx.Fail();
                    return;
                }

                recorded_nanite_draw_ = cmd;
                // GPUDrivenDraw creates/rebuilds its borrowed geometry here;
                // rebind every actual DDGI volume before any DDGI graph pass
                // records descriptors.  This helper is also called by the
                // RenderWithCommandBuffer entry point used by the Vulkan test.
                if (!RefreshDDGIFirstNativeNormalSources())
                    std::abort();
                if (!RefreshDDGIAnalyticFirstRhoSources())
                    std::abort();
            }
        );

        // Pass 1c: HZB build
        // T1.2 (C3): declare the HZB write (and depth read) so the mip chain
        // gets real barriers and downstream readers (SSGI/SSR/SPGI) order
        // against this pass instead of racing it. hzbRG (declared at function
        // scope) is imported HERE once and reused downstream; it stays
        // invalid when HZB is not ready — consumers fall back then.
        if (hzb_system_ && hzb_system_->IsReady()) {
            hzbRG = graph.ImportResource("HZBTexture", hzb_system_->GetHZBTexture());
            auto depthHZB = gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepth_HZB", gpuDraw.GetGBufferDepthSampleable());
            auto maxHzbRG = hzb_system_->HasMaxHZB() ?
                graph.ImportResource("Nanite.MaxHZB", hzb_system_->GetMaxHZBTexture()) : RGResourceHandle{};
            graph.AddPass<NanitePassData>(
                "HZBBuild",
                RGPassType::Compute,
                [hzbRG, maxHzbRG, depthHZB, cbIdx](NanitePassData& data, RenderGraphBuilder& builder) {
                    builder.Read(depthHZB, ResourceState::ShaderResource);
                    builder.Write(hzbRG, ResourceState::UnorderedAccess);
                    builder.SideEffect();
                    if (maxHzbRG.IsValid()) builder.Write(maxHzbRG, ResourceState::ShaderResource);
                    data.buffer_index = cbIdx;
                },
                [this, cbIdx](const NanitePassData& data, RenderGraphContext& ctx) {
                    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
                    if (!gpuDraw.IsInitialized()) { ctx.Fail(); return; }
                    if (!BuildMainHZB(ctx.cmdBuffer, cbIdx)) ctx.Fail();
                }
            );
            if (!batch_main_view_ && gpuDraw.HasDagGeometry() && hzb_system_->HasMaxHZB()) {
                graph.AddPass<NanitePassData>(
                    "NaniteHzbPass2Cull",
                    RGPassType::Compute,
                    [&](NanitePassData& data, RenderGraphBuilder& builder) {
                        builder.SideEffect();
                        if (maxHzbRG.IsValid()) builder.Read(maxHzbRG, ResourceState::ShaderResource);
                        data.culling_pipeline = culling_pipeline_;
                        data.scene_snapshot = scene_snapshot_.get();
                        data.view_matrix = view_matrix_;
                        data.proj_matrix = proj_matrix_;
                        data.buffer_index = cbIdx;
                    },
                    [this](const NanitePassData& data, RenderGraphContext& ctx) {
                        if (!data.culling_pipeline || !data.scene_snapshot) return;
                        if (!data.culling_pipeline->NeedsHzbOcclusionPass2()) return;
                        if (!data.culling_pipeline->ExecuteHzbOcclusionPass2(
                                ctx.cmdBuffer, *data.scene_snapshot, data.view_matrix,
                                data.proj_matrix, data.buffer_index)) {
                            ctx.Fail();
                        }
                    }
                );

                graph.AddPass<NanitePassData>(
                    "NaniteHzbPass2Draw",
                    RGPassType::Graphics,
                    [&](NanitePassData& data, RenderGraphBuilder& builder) {
                        builder.SideEffect();
                        declareNaniteTargets(builder);
                        if (!gbufferInRG) builder.Write(depthHZB, ResourceState::ShaderResource);
                        data.culling_pipeline = culling_pipeline_;
                        data.scene_snapshot = scene_snapshot_.get();
                        data.view_matrix = view_matrix_;
                        data.proj_matrix = proj_matrix_;
                        data.buffer_index = cbIdx;
                        data.frame_count = frameCount_;
                        data.streaming_manager = streaming_manager_;
                    },
                    [this](const NanitePassData& data, RenderGraphContext& ctx) {
                        if (!data.culling_pipeline || !data.culling_pipeline->HzbOcclusionPass2Ran()) return;
                        auto& gpuDrawPass2 = nanite::GPUDrivenDrawPipeline::Get();
                        if (!gpuDrawPass2.IsInitialized() || !data.scene_snapshot) {
                            ctx.Fail();
                            return;
                        }
                        gpuDrawPass2.SetViewMode(view_mode_);
                        auto cullingResults = data.culling_pipeline->GetResults();
                        if (!gpuDrawPass2.Execute(ctx.cmdBuffer, *data.scene_snapshot, data.view_matrix,
                                                  data.proj_matrix, cullingResults,
                                                  static_cast<u32>(data.frame_count), data.buffer_index,
                                                  meshlet_page_draw_ ? data.streaming_manager : nullptr,
                                                  jitter_sample_offset_, RequiresNaniteVisibility())) {
                            ctx.Fail();
                        }
                    }
                );

                graph.AddPass<NanitePassData>(
                    "HZBBuildPass2",
                    RGPassType::Compute,
                    [hzbRG, maxHzbRG, depthHZB, cbIdx](NanitePassData& data, RenderGraphBuilder& builder) {
                        builder.SideEffect();
                        builder.Read(depthHZB, ResourceState::ShaderResource);
                        builder.Write(hzbRG, ResourceState::UnorderedAccess);
                        if (maxHzbRG.IsValid()) builder.Write(maxHzbRG, ResourceState::ShaderResource);
                        data.buffer_index = cbIdx;
                    },
                    [this, cbIdx](const NanitePassData& data, RenderGraphContext& ctx) {
                        if (!culling_pipeline_ || !culling_pipeline_->HzbOcclusionPass2Ran()) return;
                        if (!BuildMainHZB(ctx.cmdBuffer, cbIdx, 1)) ctx.Fail();
                    }
                );
            }
        }

        // Attribute voxelization to its own timestamp pair, after the mesh
        // buffers and both HZB passes have completed.
        if (nanite::GlobalSDF::Get().IsInitialized()) {
            graph.AddPass<NanitePassData>(
                "GlobalSDF_Voxelization",
                RGPassType::Compute,
                [&](NanitePassData& data, RenderGraphBuilder& builder) {
                    builder.SideEffect();
                    data.scene_snapshot = scene_snapshot_.get();
                    data.buffer_index = cbIdx;
                },
                [](const NanitePassData& data, RenderGraphContext& ctx) {
                    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
                    auto& globalSDF = nanite::GlobalSDF::Get();
                    nanite::SDFVoxelizationResources voxResources;
                    voxResources.vertex_buffer = gpuDraw.GetGlobalVertexBuffer();
                    voxResources.meshlet_buffer = gpuDraw.GetGlobalMeshletBuffer();
                    voxResources.meshlet_vertices_buffer = gpuDraw.GetGlobalMeshletVerticesBuffer();
                    voxResources.meshlet_triangles_buffer = gpuDraw.GetGlobalMeshletTrianglesBuffer();
                    voxResources.instance_data_buffer = gpuDraw.GetVoxelInstanceBuffer();
                    voxResources.num_instances = static_cast<u32>(data.scene_snapshot->ActiveInstances().size());
                    globalSDF.SetVoxelizationResources(voxResources);

                    bool needed = false;
                    for (u32 c = 0; c < globalSDF.GetConfig().cascade_count; ++c) {
                        if (globalSDF.CascadeNeedsVoxelization(c)) {
                            needed = true;
                            globalSDF.DispatchVoxelization(ctx.cmdBuffer, c, data.buffer_index,
                                VoxelizationInput(gpuDraw, data.scene_snapshot));
                        }
                    }
                    if (!needed) ctx.MarkNoDispatch();
                }
            );
        }

    }

    // ========================================================================
    // Step 2: Shadow Map Module
    // ========================================================================

    ShadowMapOutputs shadowOut{};
    const auto viewportLighting = world_lights_enabled_ ? settings_.lighting :
        ResolveViewportLighting(*current_scene_, settings_.lighting);
    math::v3 lightDir = Normalize(viewportLighting.light_direction);
    ShadowMapInputs shadowIn;
    const bool shadows = settings_.quality.IsPassEnabled(RenderPassID::Shadow);
    const u32 worldSun = shadows ? SelectWorldSun(lightDir, shadowIn, cbIdx) : u32_invalid_id;
    if (shadows && shadow_module_ && NeedsShadowCascades(cbIdx)) {
        if (!shadow_module_->EnsureCascades()) {
            requires_recording_rebuild_ = true;
            return false;
        }
        shadowIn.gpu_draw_pipeline = &gpuDraw;
        shadowIn.scene_snapshot = scene_snapshot_.get();
        shadowIn.camera_position = camera_position_;
        shadowIn.view_matrix = view_matrix_;
        shadowIn.proj_matrix = proj_matrix_;
        shadowIn.light_direction = lightDir;
        shadowIn.sun_angular_diameter_deg = settings_.lighting.sun_angular_diameter_deg;
        shadowIn.current_buffer_index = cbIdx;
        shadowIn.shadow_quality = settings_.quality.shadow_quality;
        // T8.13: shadow softness knobs (Hard=0 / PCF=1 / PCSS=2).
        if (const char* e = std::getenv("SHADOW_QUALITY")) {
            shadowIn.shadow_quality = (lumen::ShadowQuality)atoi(e);
        }
        shadowOut = shadow_module_->AddPasses(graph, shadowIn);
    }
    const auto worldLights = UploadWorldLights(graph, cbIdx, &pointBuild, worldSun, shadowOut);
    if (!PrepareWorldLighting(worldLights, cbIdx)) return false;

    // ========================================================================
    // Step 3: SSAO
    // ========================================================================

    ResizeSSAOForGBuffer(graph, gpuDraw.GetGBufferNormal(), gpuDraw.GetGBufferDepthSampleable());
    const bool useSSAO = ssao_pass_ && ssao_pass_->IsInitialized() && NeedsScreenSpaceAO(true);
    lumen::LumenSSAOOutput ssaoOut{};
    if (useSSAO) {
        // Import GBuffer under UNIQUE names for SSAO — the RG should NOT know
        // these are the same physical textures written by NaniteSceneRender.
        // Metal's encoder boundary synchronization handles transitions.
        auto gbufferNormalSSAO = gbufferInRG ? gbufferNormalRG : graph.ImportResource("GBufferNormal_SSAO", gpuDraw.GetGBufferNormal());
        auto gbufferDepthSSAO = gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepth_SSAO", gpuDraw.GetGBufferDepthSampleable());
        lumen::SSAOCameraData camData{};
        camData.view_matrix = view_matrix_;
        camData.proj_matrix = proj_matrix_;
        camData.prev_view_matrix = prev_view_matrix_;   // A10: true previous-frame VP
        camData.prev_proj_matrix = prev_proj_matrix_;
        camData.frame_index = static_cast<u32>(frameCount_);
        camData.delta_time = settings_.advanced.delta_time_override;
        ssaoOut = ssao_pass_->AddPass(graph, gbufferNormalSSAO, gbufferDepthSSAO, camData, cbIdx);
    }
    if (p0rg::active) p0rg::Gate(&graph, ssao_pass_ && ssao_pass_->IsInitialized(),
        ssaoOut.ssao_output.IsValid(), ssao_pass_ ? ssao_pass_->GetFilterTexture() : handles::INVALID_RESOURCE);

    // ========================================================================
    // Step 4: Deferred Lighting
    // ========================================================================

    DeferredLightingOutputs deferredOut;
    if (deferred_module_) {
        // Import GBuffer under UNIQUE names for Deferred — same physical textures,
        // different RG identities.  No dependency chain with NaniteSceneRender.
        auto gbufferAlbedoDL = gbufferInRG ? gbufferAlbedoRG : graph.ImportResource("GBufferAlbedo_DL", gpuDraw.GetGBufferAlbedo());
        auto gbufferNormalDL = gbufferInRG ? gbufferNormalRG : graph.ImportResource("GBufferNormal_DL", gpuDraw.GetGBufferNormal());
        auto gbufferORMDL = gbufferInRG ? gbufferOrmRG : graph.ImportResource("GBufferORM_DL", gpuDraw.GetGBufferORM());
        auto gbufferDepthDL = gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepth_DL", gpuDraw.GetGBufferDepthSampleable());

        DeferredLightingInputs deferredIn;
        deferredIn.gpu_draw_pipeline = &gpuDraw;
        deferredIn.ssao_pass = useSSAO ? ssao_pass_.get() : nullptr;
        if (ssao_pass_ && ssao_pass_->IsTransientRequested()) deferredIn.ssao_rg = ssaoOut.ssao_output;
        deferredIn.measured_environment_visibility=EnvironmentVisibilityRequested(device_);
        deferredIn.view_matrix = view_matrix_;
        deferredIn.proj_matrix = proj_matrix_;
        deferredIn.camera_position = camera_position_;
        deferredIn.light_pos = math::v4{-lightDir.x, -lightDir.y, -lightDir.z, 0.0f};
        deferredIn.light_color = viewportLighting.light_color;
        deferredIn.cascade_splits = settings_.lighting.cascade_splits;
        deferredIn.shadow_matrix0 = shadowOut.shadow_matrix[0];
        deferredIn.shadow_matrix1 = shadowOut.shadow_matrix[1];
        deferredIn.shadow_matrix2 = shadowOut.shadow_matrix[2];   // P4.2
        deferredIn.shadow_matrix3 = shadowOut.shadow_matrix[3];   // P4.2
        deferredIn.raster_frame = static_cast<u32>(frameCount_);
        deferredIn.current_buffer_index = cbIdx;
        deferredIn.world_lights = worldLights;
        deferredIn.shadow_visibility_rg = shadowOut.shadow_visibility_rg;
        deferredIn.shadow_visibility_tex = shadowOut.shadow_visibility_tex;
        // VSM: blurred moments + mode flag (shader falls back to the R8
        // visibility path when vsm_enabled is false).
        deferredIn.vsm_enabled = shadowOut.vsm_enabled;
        for (u32 cascade = 0; cascade < 4; ++cascade) {
            deferredIn.shadow_moments_rg[cascade] = shadowOut.shadow_moments_rg[cascade];
            deferredIn.shadow_moments_tex[cascade] = shadowOut.shadow_moments_tex[cascade];
        }
        deferredIn.shadow_translucent_rg = shadowOut.shadow_translucent_rg;   // P4.1
        deferredIn.shadow_translucent_tex = shadowOut.shadow_translucent_tex; // P4.1
        // sun-audit P2 第二步: 探针深度可见性输入（PRIMAL_PROBE_OCC 变体）
        if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
            deferredIn.probe_depth_buf = ddgi_pass_->GetDepthBufferBySlot(cbIdx);  // 槽号（swapchain 环），诊断变体
            const auto& vol = ddgi_pass_->GetVolumeData();
            deferredIn.probe_origin_spacing = math::v4{
                vol.ProbeOrigin.x, vol.ProbeOrigin.y, vol.ProbeOrigin.z, vol.ProbeSpacing};
            deferredIn.probe_counts = math::v4{
                float(vol.ProbeCounts[0]), float(vol.ProbeCounts[1]),
                float(vol.ProbeCounts[2]),
                float(vol.ProbeCounts[0] * vol.ProbeCounts[1] * vol.ProbeCounts[2])};
        }
        deferredIn.gbuffer_albedo_rg = gbufferAlbedoDL;
        deferredIn.gbuffer_normal_rg = gbufferNormalDL;
        deferredIn.gbuffer_orm_rg = gbufferORMDL;
        deferredIn.gbuffer_depth_rg = gbufferDepthDL;
        deferredOut = deferred_module_->AddPasses(graph, deferredIn);

        // P1-B（sponza-gap-audit §4.2）: 世界空间定点 HDR 探针。参考模式
        // 相机锁定 ⇒ 固定屏幕点即固定世界点。PRIMAL_GI_PROBE=1 时把融合后
        // HDR 输出的三个探针点（左上日照拱 / 右暗拱 / 中央地面，audit
        // measurements ROI 中心 ×2 render scale）拷入 3 槽 staging ring，
        // 滞后 2 帧 Map 并打 log（线性 HDR，非显示编码）。
        if (gi_probe_enabled_ && deferredOut.deferred_output_tex != handles::INVALID_RESOURCE) {
            static ResourceHandle s_probeStaging[3] = {
                handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
            static bool s_probeStagingInit = false;
            const u32 probeSlot = static_cast<u32>(frameCount_) % 3;
            if (!s_probeStagingInit) {
                PRIMAL_LOG_STREAM(Info, "Render")
                    << "[GI-PROBE] staging init, deferredTex="
                    << deferredOut.deferred_output_tex << std::endl;
                BufferDesc pb{};
                pb.size = 64;  // 3 × RGBA16F 像素（8B）对齐 16
                pb.type = BufferType::Raw;
                pb.usage = GPUMemoryUsage::Readback;
                pb.memoryUsage = GPUMemoryUsage::Readback;
                for (u32 i = 0; i < 3; ++i) s_probeStaging[i] = graph.GetDevice().CreateBuffer(pb);
                s_probeStagingInit = true;
            }
            struct GIProbeData { rendergraph::RGResourceHandle rgTex; u32 slot; };
            graph.AddPass<GIProbeData>("GIProbeDump", RGPassType::Copy, RGPassCategory::Copy,
                [rgTex = deferredOut.deferred_output_rg, slot = probeSlot](GIProbeData& d, RenderGraphBuilder& builder) {
                    d.rgTex = rgTex; d.slot = slot;
                    builder.Read(rgTex, ResourceState::ShaderResource);
                },
                [this](const GIProbeData& d, RenderGraphContext& context) {
                    auto* res = context.graph->GetResource(d.rgTex);
                    ResourceHandle phys = res ? res->GetPhysicalHandle() : handles::INVALID_RESOURCE;
                    if (phys == handles::INVALID_RESOURCE ||
                        s_probeStaging[d.slot] == handles::INVALID_RESOURCE) return;
                    rhi::BufferTextureCopyRegion regions[3];
                    // 点位标定（display 720p → render ×2）：
                    //  arch_sunlit  (150,20)  显示亮度 ~166（日照拱顶亮带）
                    //  floor_sunlit (760,655) 显示亮度 ~239（日照地面亮带）
                    //  right_dark   (982,297) 显示亮度 ~56（暗拱间接光区）
                    const u32 px[3][2] = { {300, 40}, {1520, 1310}, {1940, 570} };  // right_dark (940,285)×2 亮度 ~5（纯间接光区）  // arch / right-arch / floor
                    for (u32 i = 0; i < 3; ++i) {
                        regions[i].bufferOffset = i * 16;
                        regions[i].bufferRowLength = 0;
                        regions[i].bufferImageHeight = 0;
                        regions[i].imageSubresource.mipLevel = 0;
                        regions[i].imageSubresource.baseArrayLayer = 0;
                        regions[i].imageSubresource.layerCount = 1;
                        regions[i].imageOffset = {static_cast<s32>(px[i][0]), static_cast<s32>(px[i][1]), 0};
                        regions[i].imageExtent = {1, 1, 1};
                    }
                    context.cmdBuffer->CopyTextureToBuffer(phys, s_probeStaging[d.slot], regions, 3);
                });
            // 滞后 2 帧 readback（同队列顺序提交，2 帧前的拷贝早已完成）
            {
                const u32 lagSlot = (probeSlot + 1) % 3;
                const u32 lagFrame = static_cast<u32>(frameCount_) - 2;
                if (static_cast<u32>(frameCount_) >= 2 &&
                    (lagFrame == 120 || lagFrame == 360 || lagFrame == 1200)) {
                    static bool s_probeMapLogged = false;
                    if (!s_probeMapLogged) {
                        s_probeMapLogged = true;
                        PRIMAL_LOG_STREAM(Info, "Render")
                            << "[GI-PROBE] lag readback attempt at frame " << frameCount_
                            << " lagFrame=" << lagFrame << std::endl;
                    }
                    if (void* p = graph.GetDevice().MapBuffer(s_probeStaging[lagSlot], 0, 64)) {
                        const u16* v = static_cast<const u16*>(p);
                        auto f16 = [](u16 h) {
                            u32 sign = (h & 0x8000u) << 16, expo = (h & 0x7C00u) >> 10, man = h & 0x03FFu;
                            u32 bits;
                            if (expo == 0) bits = sign;
                            else if (expo == 31) bits = sign | 0x7F800000u | (man << 13);
                            else bits = sign | ((expo - 15u + 127u) << 23) | (man << 13);
                            float f; std::memcpy(&f, &bits, 4); return f;
                        };
                        PRIMAL_LOG_STREAM(Info, "Render")
                            << "[GI-PROBE] frame=" << lagFrame
                            << " archHDR=(" << f16(v[0]) << "," << f16(v[1]) << "," << f16(v[2]) << ")"
                            << " rightArchHDR=(" << f16(v[4]) << "," << f16(v[5]) << "," << f16(v[6]) << ")"
                            << " floorHDR=(" << f16(v[8]) << "," << f16(v[9]) << "," << f16(v[10]) << ")"
                            << std::endl;
                        graph.GetDevice().UnmapBuffer(s_probeStaging[lagSlot]);
                    }
                }
            }
        }
    }

    // ========================================================================
    // Lightmap 互斥判定（2026-10-20 v4 转正）：lmMutex = lightmap 激活
    //（env 开 + 页已载 + 有实体）——用户定调"按正常逻辑，Lumen 不能和
    // lightmap 共存"，互斥即默认；PRIMAL_LIGHTMAP_COEXIST=1 保留并存旧
    // 形态作 A/B 诊断。激活时本帧整个 Lumen GI
    // 区不挂（Step 4.5 volume / Step 5 SC / Step 6 DDGI / Step 6.7 WRC /
    // Step 7 SC-DDGI / Step 8 SSGI / Step 8.5 SSR / Step 9 SPGI+GIGather /
    // Step 10 fusion 全部让路），composite 以 deferred 直射输出为底图——
    // "开 lightmap ⇒ Lumen GI 完全关闭"。e2e：墙区 (14,14,14)=直射-only，
    // 地板烘焙带 50,688px 与 OFF 显著差异（§6.5）。
    // 【根因已定罪（§6.5 二分）】互斥态 UV pass(render) 与 composite(render)
    // 直连时 uv_rt_ 附件写入对紧随采样不可见（COLOR→SRO 屏障已发出仍失效，
    // MoltenVK tiler 的 render→render 直连缺编码器边界落盘）——修复 =
    // AddUVPrePass 内互斥态追加 16B dummy 拷贝 pass（非 render 编码器切入
    // 即恢复；二分证据：refl_specular(Compute) 单块放开即恢复、fusion 两
    // render pass 放开仍死）。并存态零影响（不挂 flush，v2 图形状原样）。
    // 零影响不变式：无烘焙场景 IsActive=false ⇒ lmMutex=false ⇒ Lumen 照常。
    // ========================================================================
    const bool lmMutex = LightmapExclusive();

    // ========================================================================
    // Step 4.5: Volume (Froxel Fog or Ray March)
    // ========================================================================

    // Helper: collect SDF cascade RG handles (shared by both VolumePass and FroxelFogPass)
    auto collectSDFCascades = [&](auto& volIn) {
        auto& globalSDF = nanite::GlobalSDF::Get();
        if (globalSDF.IsInitialized()) {
            for (u32 c = 0; c < std::min(3u, globalSDF.GetConfig().cascade_count); ++c) {
                const auto& cascade = globalSDF.GetCascade(c);
                if (cascade.sdf_texture != handles::INVALID_RESOURCE) {
                    std::string name = "SDFCascade" + std::to_string(c) + "_Volume";
                    auto sdfRG = graph.ImportResource(name, cascade.sdf_texture);
                    if (c == 0) volIn.sdf_cascade_0 = sdfRG;
                    else if (c == 1) volIn.sdf_cascade_1 = sdfRG;
                    else if (c == 2) volIn.sdf_cascade_2 = sdfRG;
                }
            }
        }
    };

    volume::VolumeOutput volumeOut;
    if (!lmMutex && froxel_fog_pass_ && froxel_fog_pass_->IsInitialized()) {
        volume::FroxelInputs froxelIn;
        froxelIn.gbuffer_depth = gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepth_Volume", gpuDraw.GetGBufferDepthSampleable());
        froxelIn.scene_color = deferredOut.deferred_output_rg;
        froxelIn.shadow_map = shadowOut.shadow_visibility_rg;
        froxelIn.shadow_matrix0 = shadowOut.shadow_matrix[0];
        froxelIn.shadow_matrix1 = shadowOut.shadow_matrix[1];
        // P2-B（sponza-gap-audit §4.6）: 雾的阴影输入换成 light-space VSM
        // moments + 全 4 级联矩阵。屏幕空间表面可见性图不再被雾采样（屏幕 UV
        // 与 light VP UV 不对应，表面可见性不描述空间点遮挡）。
        // P1（sponza-gap-reaudit §4.4）: 同时传入 PCSS 深度图；无 moments
        // （默认 PCSS）时 FroxelFogPass 自动切换 shadow_mode=2 深度比较，
        // 不再恒 lit。级联数按 4 传入，模式由纹理有效性在 pass 内决定。
        // SetFroxelShadowsEnabled(false)（FROXEL_NO_SHADOW）→ 恒 lit 对照组。
        if (froxel_shadows_enabled_) {
            for (u32 c = 0; c < 4; ++c) {
                froxelIn.shadow_moments[c] = shadowOut.shadow_moments_rg[c];
                froxelIn.shadow_matrices[c] = shadowOut.shadow_matrix[c];
                froxelIn.shadow_depth[c] = shadowOut.shadow_depth_rg[c];
            }
            froxelIn.shadow_cascade_count = 4u;
        }
        collectSDFCascades(froxelIn);

        // WP2（froxel-upgrade 计划 §4）: 上一帧 SPGI 过滤输出作为雾环境项。
        // 雾积分（Step 4.5）先于本帧 SPGI 重写该纹理执行，读到的是最近完成
        // 帧——体积雾低频，上一帧辐照可接受（计划认可的退路）。SPGI 关闭时
        // 句柄 INVALID，integrate 走硬编码天空色 fallback（G1-G5 基准行为）。
        // 有意不走 RG 跟踪：SPGI pass 自管理该纹理，跨帧直读与 froxel
        // 模块自有纹理同模式。
        if (screen_probe_pass_ && !camera_cut_this_frame_)
            froxelIn.spgi_ambient_tex = screen_probe_pass_->GetFilteredOutputTexture();

        volume::VolumeCameraData volCam{};
        volCam.camera_position = camera_position_;
        volCam.view_matrix = view_matrix_;
        volCam.proj_matrix = proj_matrix_;
        volCam.light_direction = Normalize(settings_.lighting.light_direction);
        volCam.light_color = {settings_.lighting.light_color.x, settings_.lighting.light_color.y, settings_.lighting.light_color.z};
        volCam.frame_index = static_cast<u32>(frameCount_);
        froxelIn.camera_data = volCam;
        froxelIn.width = render_width_;
        froxelIn.height = render_height_;

        auto froxelOut = froxel_fog_pass_->AddPass(graph, froxelIn);
        volumeOut.volume_scatter = froxelOut.volume_scatter;
        volumeOut.valid = froxelOut.valid;
    } else if (!lmMutex && volume_pass_ && volume_pass_->IsInitialized()) {
        volume::VolumeInputs volIn;
        volIn.gbuffer_depth = gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepth_Volume", gpuDraw.GetGBufferDepthSampleable());
        volIn.scene_color = deferredOut.deferred_output_rg;
        volIn.shadow_map = shadowOut.shadow_visibility_rg;
        collectSDFCascades(volIn);

        volume::VolumeCameraData volCam{};
        volCam.camera_position = camera_position_;
        volCam.view_matrix = view_matrix_;
        volCam.proj_matrix = proj_matrix_;
        volCam.light_direction = Normalize(settings_.lighting.light_direction);
        volCam.light_color = {settings_.lighting.light_color.x, settings_.lighting.light_color.y, settings_.lighting.light_color.z};
        volCam.frame_index = static_cast<u32>(frameCount_);
        volIn.camera_data = volCam;
        volIn.width = render_width_;
        volIn.height = render_height_;
        volumeOut = volume_pass_->AddPass(graph, volIn);
    }

    // ========================================================================
    // Step 4.6: Fluid Render
    // ========================================================================

    fluid::FluidOutput fluidOut;

    // ========================================================================
    // Step 5: Surface Cache
    // ========================================================================

    const u32 giFrame = GIFrame(static_cast<u32>(frameCount_));

    RGResourceHandle scLightingRG;
    RGResourceHandle scNodirectRG;   // [E0-B]
    if (!lmMutex && surface_cache_pass_ && surface_cache_pass_->IsInitialized()) {
        lumen::SurfaceCacheFrameData frameData{};
        frameData.camera_position = {camera_position_.x, camera_position_.y, camera_position_.z};
        frameData.frame_index = static_cast<u32>(frameCount_);
        // T3.2/T3.2+: 方向与颜色来自单一太阳合同（真实太阳 light_color 进
        // SC 备用色；灯表经 FillSCLightList × SC_DIRECT_SCALE）。
        FillSurfaceCacheSunLight(frameData, settings_, current_scene_, world_lights_enabled_, worldLights);

        // GBuffer-gather capture: real rendered surfaces → card atlas.
        frameData.inv_view_projection = Inverse(proj_matrix_ * view_matrix_);
        frameData.render_width  = render_width_;
        frameData.render_height = render_height_;
        frameData.gbuffer_depth  = gpuDraw.GetGBufferDepthSampleable();
        frameData.gbuffer_albedo = gpuDraw.GetGBufferAlbedo();
        frameData.gbuffer_normal = gpuDraw.GetGBufferNormal();

        // Probe-fed indirect (Lumen hierarchy): previous-frame near-volume
        // irradiance — SC runs before the DDGI update, so previousIndex is
        // the last fully integrated result. Shadowed texels gather their
        // bounce from these probes instead of collapsing to black.
        // Phase 1d: 槽位单一事实源 DDGISlotMap.h。
        if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
            const auto ddgiSlots = lumen::DDGISlotsForFrame(static_cast<u32>(frameCount_));
            const auto& vol = ddgi_pass_->GetVolumeData();
            frameData.ddgi_irradiance = ddgi_pass_->GetIrradianceBufferBySlot(ddgiSlots.previousIndex);
            // C 系列：同槽位探针深度——LightEval gather 的 Chebyshev 可见性。
            frameData.ddgi_depth = ddgi_pass_->GetDepthBufferBySlot(ddgiSlots.previousIndex);
            // GI 根治 Phase 3.2: 同源 openSky 统计（天空分类）。
            frameData.ddgi_opensky = ddgi_pass_->GetOpenSkyBuffer();
            if (ddgi_pass_->UsesMeasuredVisibility() && ddgi_pass_->GetLastUpdateCount() &&
                vol.SdfVoxelSizes[2].w == 1.0f &&
                frameData.frame_index && vol.FrameIndex == frameData.frame_index - 1u)
                frameData.ddgi_relocated_origins = ddgi_pass_->GetRelocatedOriginsBuffer();
            frameData.ddgi_origin = {vol.ProbeOrigin.x, vol.ProbeOrigin.y, vol.ProbeOrigin.z};
            frameData.ddgi_spacing = vol.ProbeSpacing;
            frameData.ddgi_counts[0] = vol.ProbeCounts[0];
            frameData.ddgi_counts[1] = vol.ProbeCounts[1];
            frameData.ddgi_counts[2] = vol.ProbeCounts[2];
            // C1-H3 hardening: only flag the feed valid when the buffer handle
            // is real — ddgi_valid=1 with the card_dispatch stand-in bound made
            // LightEval walk a 48B-struct array as a 9×float4-per-probe buffer.
            frameData.ddgi_valid =
                (frameData.ddgi_irradiance != handles::INVALID_RESOURCE) ? 1u : 0u;
        }

        // G2 capture 侧（2026-09-16）: 卡片直射可见性消费与表面同源的 PCSS
        // 深度（薄墙不再被粗 SDF 漏光烘焙成假直射）
        for (u32 c = 0; c < 4; ++c) {
            frameData.shadow_depth[c] = shadowOut.shadow_depth_rg[c];
            frameData.shadow_matrices[c] = shadowOut.shadow_matrix[c];
        }
        frameData.shadow_cascade_count = shadowOut.shadow_cascade_count;

        ResourceHandle nullLightBuf{handles::INVALID_RESOURCE};
        // T8.12: card-view capture (SC_CARDVIEW=1) — runs instead of the
        // screen-space gather inside AddPass.
        if (surface_cache_pass_->IsCardViewEnabled() && scene_snapshot_) {
            surface_cache_pass_->AddCardCapturePasses(graph, *scene_snapshot_, static_cast<u32>(frameCount_),
                    worldLights.immutable_material != handles::INVALID_RESOURCE ? worldLights.scene_epoch : 0);
        }
        {
            lumen::SurfaceCacheFrameData frameDataGi = frameData;
            frameDataGi.gi_frame = giFrame;
            frameDataGi.lighting_needed = NeedsSurfaceLighting();
            recorded_surface_cache_ = true;
            const auto scOut = surface_cache_pass_->AddPass(graph, RGResourceHandle{}, nullLightBuf,
                                                            frameDataGi, static_cast<u32>(frameCount_));
            sc_pass_available_this_frame_ = scOut.lighting_atlas.IsValid();
            // T1.1 (C2): reuse the producer's own RG identity instead of
            // re-importing the same physical atlas as "SCLightingAtlas".
            scLightingRG = scOut.lighting_atlas;
            scNodirectRG = scOut.lighting_nodirect_atlas;   // [E0-B]
        }

        if (screen_probe_pass_ && screen_probe_pass_->IsInitialized()) {
            // X2/A3: SC 数据走统一 Cache View（atlas_size/cardCount 与旧
            // settings 传值同源，上传逐字节等价）
            const auto scView = surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_));
            // 2026-09-22 排障：scAvail=NO（Vulkan sponza）一次性打印各字段
            {
                static bool scDbg = false;
                if (!scDbg) { scDbg = true;
                    PRIMAL_LOG_STREAM(Error, "Render")
                        << "[SC-DIAG] atlas=" << scView.atlas_size
                        << " lighting=" << (scView.lighting_atlas != rhi::handles::INVALID_RESOURCE)
                        << " card_data=" << (scView.card_data != rhi::handles::INVALID_RESOURCE)
                        << " card_lookup=" << (scView.card_lookup != rhi::handles::INVALID_RESOURCE)
                        << " grid_offsets=" << (scView.grid_offsets != rhi::handles::INVALID_RESOURCE)
                        << " grid_cards=" << (scView.grid_cards != rhi::handles::INVALID_RESOURCE)
                        << " max_cards=" << scView.max_card_count
                        << " card_count=" << scView.card_count << std::endl; }
            }
            screen_probe_pass_->SetSurfaceCacheData(scView);
            // Opt-in validated first-surface owner qualification. SC owner IDs
            // are exactly snapshot order; ambiguous proxy contracts stay unknown.
            std::vector<math::u32v4> zeroOwners;
            if (scene_snapshot_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan &&
                screen_probe_pass_->GetParams().near_field_mode != 0) {
                zeroOwners = ScreenProbeOwners(scene_snapshot_->ActiveInstances(), GetCurrentScene()->GetProxies(),
                                               u32(frameCount_), screen_probe_pass_->GetParams().require_measured_transport);
            }
            if (ddgi_pass_ && ddgi_pass_->UsesMeasuredVisibility())
                surface_cache_pass_->PrepareGeometryConsumer(static_cast<u32>(frameCount_));
            screen_probe_pass_->SetFirstSurfaceInputs(surface_cache_pass_.get(),std::move(zeroOwners),
                nanite::GPUDrivenDrawPipeline::Get().GetMaterialDataBuffer());
        }

        if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
            // X2/A3: SC→DDGI trace 注入走统一 Cache View
            ddgi_pass_->SetSurfaceCacheResources(
                surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_)));
        }
    }

    // ========================================================================
    // Step 6: DDGI
    // ========================================================================

    lumen::LumenDDGIOutput ddgiOut;
    if (!lmMutex && ddgi_pass_ && ddgi_pass_->IsInitialized()) {
        lumen::DDGICameraData camData{};
        camData.camera_position = camera_position_;
        camData.view_matrix = view_matrix_;
        camData.proj_matrix = proj_matrix_;
        camData.prev_view_matrix = prev_view_matrix_;   // A10: true previous-frame VP
        camData.prev_proj_matrix = prev_proj_matrix_;
        FillDDGISunLight(camData, settings_, world_lights_enabled_);
        camData.frame_index = static_cast<u32>(frameCount_);
        camData.gi_frame_index = giFrame;
        camData.gi_content_ready = gi_content_ready_frame_!=0xFFFFFFFFu;
        camData.delta_time = settings_.advanced.delta_time_override;

        RGResourceHandle prevColor;
        if (deferredOut.deferred_output_tex != handles::INVALID_RESOURCE) {
            prevColor = graph.ImportResource("PrevFrameColor", deferredOut.deferred_output_tex);
        }
        // B11/Phase 2.3: 回灌 pre-gain GI 缓冲（FusionIndirect 输出）——
        // 融合增益与直射不再进探针回路（直射供给由 SC 卡片负责）。
        // Phase 2a: 默认断边（env =1 回接）。断边态 radiance_depth 置无效
        // → finalize validity.y=0 → samplePrevColor 短路，prev-screen 分支
        // 落 analytic——**不**绑 deferred 直射输出当 radiance（防"直射绕过
        // 遮挡二次入账"复发，审计 §2.2/计划 §2a 决策）。
        if (RGResourceHandle fused = MakeProbeRadianceSource(graph, cbIdx); fused.IsValid()) {
            prevColor = fused;
            camData.radiance_is_previous_frame = true;
        }
        if (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
            device_->GetPlatform() == rhi::RHIPlatform::D3D12) {
            camData.screen_depth = gbufferInRG ? gbufferDepthRG : graph.ImportResource("DDGI_CurrentScreenDepth", gpuDraw.GetGBufferDepthSampleable());
            if (camData.radiance_is_previous_frame) {
                if (depth_history_ && !camera_cut_this_frame_) {
                    const auto previous = depth_history_->GetPreviousFrameDepth(static_cast<u32>(frameCount_));
                    if (previous.is_valid && previous.texture != handles::INVALID_RESOURCE)
                        camData.radiance_depth = graph.ImportResource("DDGI_RadianceDepth", previous.texture);
                }
            }
            // 断边默认态：radiance_depth 保持无效 = 屏域 radiance 档关断
            // （省一次历史深度解析）；screen_depth 仍供 albedo/遮挡查询。
        }

        if (surface_cache_pass_ && ddgi_pass_->UsesMeasuredVisibility()) {
            const u32 slot=static_cast<u32>(frameCount_)%3u;
            surface_cache_pass_->PrepareGeometryConsumer(slot);
            for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
                if (ddgi_volumes_[vi])
                    ddgi_volumes_[vi]->SetMeasuredGeometrySource(*surface_cache_pass_, static_cast<u32>(frameCount_));
            }
        }
        ddgiOut = ddgi_pass_->AddPass(graph, prevColor, camData,
                                       static_cast<u32>(frameCount_), scLightingRG);

        // T5.5: secondary volumes (no SC atlas — card data is near-field).
        if (NeedsFarProbeUpdates()) {
            for (u32 vi = 1; vi < ddgi_volume_count_; ++vi) {
                if (ddgi_volumes_[vi] && ddgi_volumes_[vi]->IsInitialized()) {
                    ddgi_volumes_[vi]->AddPass(graph, prevColor, camData,
                                               static_cast<u32>(frameCount_), RGResourceHandle{});
                }
            }
        }
    }

    // ========================================================================
    // Step 6.7: [WRC] World Space Radiance Cache（设计文档 §4 Stream A）。
    // PRIMAL_WRC_ENABLE=0 时 wrc_volume_count_==0，本块整体跳过（零行为
    // 变化）。能量单向律：WRC 只在此被 SC 填充（trace 采样），消费在 SPGI
    // 远场（fallback_spgi_to_wrc 边，A3）——绝不回灌 SC/DDGI。
    // ========================================================================
    if (!lmMutex && wrc_volume_count_ > 0 && NeedsWorldRadianceCache()) {
        for (u32 vi = 0; vi < wrc_volume_count_; ++vi) {
            if (!wrc_volumes_[vi] || !wrc_volumes_[vi]->IsInitialized()) continue;
            if (vi == 0 && surface_cache_pass_) {
                // X2/A3 同款视图签名：SC 数据走统一 Cache View（独立接线
                // block，§1.2-2）。SC 首帧完成前强制绑 dummy 2D（占位在
                // WRC dispatch 内一次性转换到 SRO）——避免 SC atlas 首帧
                // 布局/内容未定时进入采样描述符。
                if (frameCount_ >= 1) {
                    wrc_volumes_[vi]->SetSurfaceCacheResources(
                        surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_)));
                } else {
                    wrc_volumes_[vi]->ClearSurfaceCacheResources();
                }
            }
            lumen::WRCCameraData wrcCam{};
            wrcCam.light_direction = rhi::math::Normalize(settings_.lighting.light_direction);
            wrcCam.light_color = {settings_.lighting.ddgi_light_color.x,
                                  settings_.lighting.ddgi_light_color.y,
                                  settings_.lighting.ddgi_light_color.z};
            // 天空单一事实源：与 DDGI 同一 GIDebug 档位（中性色调，T8.13 P4）。
            // [2026-09-20 观感轮] 天空色改中性 1.0：旧 {tier,tier,tier} 与
            // SkyColor.w 档位相乘成 tier²（0.15² = 0.0225），WRC 逃逸射线的
            // 天空供给被压死——二层中庭的天光梯度（Lumen 参考的主要来源）
            // 因此消失。档位语义由 w 单次承载。
            wrcCam.sky_color = worldLights.procedural_sky_scale;
            wrcCam.frame_index = static_cast<u32>(frameCount_);
            const RGResourceHandle scRG = (vi == 0) ? scLightingRG : RGResourceHandle{};
            wrc_volumes_[vi]->BeginProbeReadbacks(cbIdx);
            wrc_volumes_[vi]->AddPass(graph, wrcCam, static_cast<u32>(frameCount_), scRG);
        }
    }

    // ========================================================================
    // Step 7: SC→DDGI Integration
    // ========================================================================

    // X3/A6 轴4: propagate_sc_to_ddgi=false 跳过喂食边（RG 不声明该 pass，
    // DDGI 回落自身 trace 链）；默认 true 保持 SC→DDGI AddPass 不变。
    if (!lmMutex && settings_.lumen.axes.propagate_sc_to_ddgi && NeedsGlossyProbeIrradiance() &&
        scLightingRG.IsValid() && sc_ddgi_module_ && surface_cache_pass_ && ddgi_pass_) {
        SCDDGIInputs scDDGIIn;
        scDDGIIn.ddgi_pass = ddgi_pass_.get();
        scDDGIIn.surface_cache_pass = surface_cache_pass_.get();
        scDDGIIn.frame_index = static_cast<u32>(frameCount_);
        scDDGIIn.current_buffer_index = cbIdx;
        scDDGIIn.synchronous_frame = true; // Render owns and waits for this command
        scDDGIIn.sc_lighting_rg = scLightingRG;
        scDDGIIn.ddgi_irradiance = ddgiOut.ddgi_irradiance;
        scDDGIIn.ddgi_irradiance_hist = ddgiOut.ddgi_irradiance_hist;
        sc_ddgi_module_->AddPass(graph, scDDGIIn);
    }

    // ========================================================================
    // Step 8: SSGI (Screen Space GI)
    // ========================================================================

    lumen::LumenSSGIOutput ssgiOut;
    // T8.13: SSGI/SPGI are alternative screen-space GI solutions — running
    // both costs 31ms GPU (18.3+12.6, 85% of frame) with overlapping
    // contribution (T8.7 A/B: SSGI ≈ 0 where SPGI exists). Policy: SPGI
    // active ⇒ SSGI passes skipped; SSGI_FORCE=1 keeps both for A/B.
    const bool spgiActive = screen_probe_pass_ && screen_probe_pass_->IsInitialized();
    const bool ssgiSuppressed = (spgiActive || world_bounce_reference_.ReusesStaticInputs()) && !std::getenv("SSGI_FORCE");
    if (!lmMutex && ssgi_pass_ && ssgi_pass_->ReadyFor(render_width_, render_height_) && hzb_system_ && !ssgiSuppressed) {
        auto gbufferNormalSSGI = gbufferInRG ? gbufferNormalRG : graph.ImportResource("GBufferNormal_SSGI", gpuDraw.GetGBufferNormal());
        auto gbufferDepthSSGI = gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepth_SSGI", gpuDraw.GetGBufferDepthSampleable());
        auto gbufferVelocitySSGI = graph.ImportResource("GBufferVelocity_SSGI", gpuDraw.GetGBufferVelocity());
        // T1.2 (C3): reuse the HZBBuild producer identity when it exists
        auto hzbHandle = hzbRG.IsValid()
            ? hzbRG
            : graph.ImportResource("HZBTexture_SSGI", hzb_system_->GetHZBTexture());

        RGResourceHandle prevColorSSGI;
        if (deferredOut.deferred_output_tex != handles::INVALID_RESOURCE) {
            prevColorSSGI = graph.ImportResource("PrevFrameColor_SSGI", deferredOut.deferred_output_tex);
        }

        lumen::SSGICameraData ssgiCam{};
        ssgiCam.view_matrix = view_matrix_;
        ssgiCam.proj_matrix = proj_matrix_;
        ssgiCam.prev_view_matrix = prev_view_matrix_;   // A10: true previous-frame VP
        ssgiCam.prev_proj_matrix = prev_proj_matrix_;
        ssgiCam.frame_index = static_cast<u32>(frameCount_);
        ssgiCam.delta_time = 0.016f;
        ssgiCam.camera_cut = camera_cut_this_frame_;
        PrepareSSGIReprojection(*ssgi_pass_, gpuDraw, depth_history_.get(), ssgiCam);

        ssgiOut = ssgi_pass_->AddPass(graph, gbufferNormalSSGI, gbufferDepthSSGI,
            gbufferVelocitySSGI, hzbHandle, prevColorSSGI,
            ssgiCam, static_cast<u32>(frameCount_),
            hzb_system_->GetMipLevels());
    }

    // ========================================================================
    // Step 8.5: SSR (Screen-Space Reflections)
    // ========================================================================
    // SSR traces reflection rays through the HZB, temporally accumulates, then
    // upsamples to full-res with roughness attenuation. The output is a pure
    // reflection-color texture that FusionComposite blends additively into the
    // scene. GBuffer ORM (.g=roughness, .b=metallic) gates reflection strength.
    PostProcess::SSRPassData ssrOut;
    if (!lmMutex && CanTraceScreenReflections()) {
        RGResourceHandle hdrSSR;
        if (deferredOut.deferred_output_rg.IsValid()) {
            hdrSSR = deferredOut.deferred_output_rg;
        } else if (deferredOut.deferred_output_tex != handles::INVALID_RESOURCE) {
            hdrSSR = graph.ImportResource("SSR_HdrSource", deferredOut.deferred_output_tex);
        }
        auto depthSSR = gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepth_SSR", gpuDraw.GetGBufferDepthSampleable());
        // T1.2 (C3): reuse the HZBBuild producer identity when it exists
        auto hzbSSR = hzbRG.IsValid()
            ? hzbRG
            : graph.ImportResource("HZBTexture_SSR", hzb_system_->GetHZBTexture());
        auto velSSR   = graph.ImportResource("GBufferVelocity_SSR", gpuDraw.GetGBufferVelocity());
        auto ormSSR   = graph.ImportResource("GBufferORM_SSR", gpuDraw.GetGBufferORM());

        math::m4x4 invProj = Inverse(proj_matrix_);
        ssrOut = PostProcess::AddSSRPass(graph, hdrSSR, depthSSR, hzbSSR, velSSR, ormSSR,
            render_width_, render_height_, static_cast<u32>(frameCount_),
            proj_matrix_, invProj, settings_.ssr, hzb_system_->GetMipLevels(), camera_cut_this_frame_);
    }

    // ========================================================================
    // Step 9: Screen Probe GI
    // ========================================================================

    lumen::ScreenProbeGIOutput spgiOut;
    const bool currentLighting = UseCurrentProbeLighting(scLightingRG, deferredOut.deferred_output_rg,
                                                         ddgiOut.ddgi_irradiance);
    if (!lmMutex && screen_probe_pass_ && screen_probe_pass_->IsInitialized() &&
        (frameCount_ > 0 || currentLighting) &&
        (!world_bounce_reference_.ReusesStaticInputs() || neural_capture_module_ || neural_denoise_module_ || neural_nr_module_)) {
        // [WRC] A3（fallback_spgi_to_wrc 边）：远场段优先消费 WRC。near volume
        // 的 cache view + 消费计数缓冲传入；边关断/WRC 未启用 → 空视图
        // （shader 走冻结的 DDGI 回退边，行为与 A3 前一致）。
        {
            bool wrcEdge = settings_.lumen.wrc_spgi_consume &&
                           wrc_volume_count_ > 0 &&
                           wrc_volumes_[0] && wrc_volumes_[0]->IsInitialized();
            if (wrcEdge) {
                screen_probe_pass_->SetWRCCacheData(
                    wrc_volumes_[0]->GetCacheView(static_cast<u32>(frameCount_)),
                    wrc_volumes_[0]->GetConsumeCounterBuffer(), true);
            } else {
                screen_probe_pass_->SetWRCCacheData(lumen::WRCCacheView{},
                                                    rhi::handles::INVALID_RESOURCE, false);
            }
        }
        // T2.2: DDGI probe fallback for miss rays.
        if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
            if (settings_.lumen.axes.fallback_spgi_to_ddgi) {
                const auto slots = lumen::DDGISlotsForFrame(static_cast<u32>(frameCount_));
                screen_probe_pass_->SetDDGIFallbackData(ddgi_pass_->GetVolumeViewBySlot(
                    currentLighting ? slots.currentIndex : slots.previousIndex));
            } else {
                // X3/A6 轴4: fallback 边关断 → Clear 语义（空 view 置
                // ddgi_fallback_available_=false，miss 回落天空常量）
                screen_probe_pass_->SetDDGIFallbackData(lumen::DDGIVolumeView{});
            }
        }
        auto spDepth = gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepth_SP", gpuDraw.GetGBufferDepthSampleable());
        auto spNormal = gbufferInRG ? gbufferNormalRG : graph.ImportResource("GBufferNormal_SP", gpuDraw.GetGBufferNormal());

        RGResourceHandle spRadiance;
        if (deferredOut.deferred_output_rg.IsValid()) {
            spRadiance = deferredOut.deferred_output_rg;
        } else if (!screen_probe_pass_->GetParams().require_measured_transport) {
            spRadiance = graph.ImportResource("SPBlackFallback", black_texture_);
        }

        lumen::ScreenProbeCameraData spCam{};
        if (screen_probe_pass_->GetParams().require_measured_transport)
            spCam.raster_jitter = [&gpuDraw](u32 frame, math::v2& j) { return gpuDraw.GetLastRasterJitterNDC(frame, j); };
        spCam.view_matrix = view_matrix_;
        spCam.proj_matrix = proj_matrix_;
        spCam.prev_view_matrix = prev_view_matrix_;
        spCam.prev_proj_matrix = prev_proj_matrix_;
        if (camera_cut_this_frame_ && screen_probe_pass_) {
            screen_probe_pass_->RequestTemporalReset();   // A11
        }
        // T1.1 (C2): single RG identity for the SC lighting atlas
        if (screen_probe_pass_ && scLightingRG.IsValid()) {
            screen_probe_pass_->SetExternalLightingRG(scLightingRG);
            screen_probe_pass_->SetExternalNoDirectLightingRG(scNodirectRG);   // [E0-B]
        }
        spCam.camera_position = camera_position_;
        spCam.frame_index = static_cast<u32>(frameCount_);

        // T5.1: HZB near-field input for the hybrid split trace.
        RGResourceHandle spHzb;
        if (hzb_system_) {
            // T1.2 (C3): reuse the HZBBuild producer identity when it exists
            spHzb = hzbRG.IsValid()
                ? hzbRG
                : graph.ImportResource("HZBTexture_SPGI", hzb_system_->GetHZBTexture());
            screen_probe_pass_->SetHZBData(hzb_system_->GetHZBTexture(),
                                           hzb_system_->GetMipLevels());
        }
        spgiOut = screen_probe_pass_->AddPass(graph, spDepth, spNormal,
            spRadiance, spCam, static_cast<u32>(frameCount_), spHzb,
            currentLighting ? ddgiOut.ddgi_irradiance : RGResourceHandle{});

        // M1 采集：SPGI gather 输出（Denoise 前）+ GBuffer 特征 → Welford
        // 累积（PRIMAL_NEURAL_CAPTURE=1 门控；未激活时零足迹）。
        if (neural_capture_module_ && neural_capture_module_->IsInitialized()) {
            NeuralCaptureInputs capIn;
            capIn.spgi_gi_output = spgiOut.gi_output;
            capIn.gbuffer_depth = spDepth;
            capIn.gbuffer_normal = spNormal;
            capIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
            capIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
            capIn.current_buffer_index = static_cast<u32>(frameCount_);
            capIn.camera_cut = camera_cut_this_frame_;
            capIn.source_frame = frameCount_;
            neural_capture_module_->AddPass(graph, capIn);
        }
 
        // M1 神经降噪推理（env 门控；与捕获共用同一 SPGI 输出口）。
        if (neural_denoise_module_ && neural_denoise_module_->IsInitialized()) {
            NeuralDenoiseInputs dnIn;
            dnIn.spgi_gi_output = spgiOut.gi_output;
            dnIn.gbuffer_depth = spDepth;
            dnIn.gbuffer_normal = spNormal;
            dnIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
            dnIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
            dnIn.current_buffer_index = cbIdx;
            neural_denoise_module_->AddPass(graph, dnIn);
        }
        // NR transformer 推理（PRIMAL_NEURAL_NR 门控；与降噪共用 SPGI 输出口）。
        if (neural_nr_module_ && neural_nr_module_->IsInitialized()) {
            NeuralNRInputs nrIn;
            nrIn.spgi_gi_output = spgiOut.gi_output;
            nrIn.gbuffer_depth = spDepth;
            nrIn.gbuffer_normal = spNormal;
            nrIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
            nrIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
            nrIn.current_buffer_index = cbIdx;
            nrIn.camera_cut = camera_cut_this_frame_;
            neural_nr_module_->AddPass(graph, nrIn);
        }
    }

    // ========================================================================
    // Step 9: GI Gather (DDGI → half-res screen texture)
    // ========================================================================

    GIGatherOutputs giOut;
    if (!lmMutex && gi_gather_module_ && ddgi_pass_ && ddgi_pass_->IsInitialized() && lumen::GIDebug().gi_gather) {
        // Import GBuffer under UNIQUE names for GIGather — same physical textures,
        // different RG identities.
        auto gbufferDepthGI = gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepthGI", gpuDraw.GetGBufferDepthSampleable());
        auto gbufferNormalGI = gbufferInRG ? gbufferNormalRG : graph.ImportResource("GBufferNormalGI", gpuDraw.GetGBufferNormal());
        GIGatherInputs giIn;
        ConfigureGatherVolumes(giIn);
        giIn.static_probe_volume = static_probe_volume_.get();
        giIn.gbuffer_depth = gpuDraw.GetGBufferDepthSampleable();
        giIn.gbuffer_normal = gpuDraw.GetGBufferNormal();
        giIn.gbuffer_orm = gpuDraw.GetGBufferORM();
        giIn.gbuffer_depth_rg = gbufferDepthGI;
        giIn.gbuffer_normal_rg = gbufferNormalGI;
        auto gbufferOrmGI = gbufferInRG ? graph.ImportResource("GBufferOrm", gpuDraw.GetGBufferORM()) : graph.ImportResource("GBufferOrmGI", gpuDraw.GetGBufferORM());
        giIn.gbuffer_orm_rg = gbufferOrmGI;
        giIn.view_matrix = view_matrix_;
        giIn.proj_matrix = proj_matrix_;
        giIn.current_buffer_index = cbIdx;
        giIn.frame_index = static_cast<u32>(frameCount_);
        giIn.fallback_texture = black_texture_;
        ConfigureGatherGeometry(giIn,cbIdx);
        giOut = gi_gather_module_->AddPasses(graph, giIn);
    }

    // ========================================================================
    // Step 10: GI Fusion Composite
    // ========================================================================

    // Lightmap UV pre-pass（v3：UpdateFrame 已提前到 Step 4 后的互斥判定；
    // 此处仅挂 pre-pass。lmMutex 时 fusion 区整体缺席，composite 以
    // deferred 直射输出为底图）。
    if (lightmap_module_) {
        LightmapModule::FrameInputs lmFrame;
        lmFrame.frame_index = static_cast<u32>(frameCount_);
        lmFrame.render_width = render_width_;
        lmFrame.render_height = render_height_;
        lmFrame.view_projection = LightmapUvPassViewProjection(proj_matrix_, view_matrix_);
        lmFrame.gbuffer_depth_rg = gbufferDepthRG;
        lmFrame.encoder_flush = lmMutex;
        lightmap_module_->AddUVPrePass(graph, lmFrame);
    }

    FusionOutputs fusionOut;
    // [2026-11-02 合并轮] lmMutex 语义收窄：lightmap 激活仍禁 diffuse GI
    // fusion（fuseGI——防间接双计，v4 用户定调不变），但 dev 新增的
    // environment-specular 通道（environment_only 模式）放行——镜面环境
    // 项不消费 GI diffuse 输入，与烘焙间接无双重计能量，且正是 lightmap
    // 态质感（SSR/镜面缺席）修复方向的第一步。
    const bool fuseGI = !lmMutex &&
                        (settings_.quality.enable_ssgi || settings_.quality.enable_ssr ||
                         settings_.quality.enable_screen_probes) && lumen::GIDebug().fusion;
    if (fusion_module_ && (fuseGI || deferredOut.environment_specular_rg.IsValid() || volumeOut.valid)) {
        const auto environmentVisibility=AddEnvironmentVisibility(graph,gpuDraw,cbIdx,gbufferDepthRG,gbufferNormalRG,gbufferOrmRG);
        FusionInputs fusionIn;
        fusionIn.environment_visibility_required=EnvironmentVisibilityRequested(device_);
        fusionIn.environment_visibility_rg=environmentVisibility.visibility_rg;
        fusionIn.environment_visibility_tex=environmentVisibility.visibility_tex;
        fusionIn.environment_specular_rg = deferredOut.environment_specular_rg;
        fusionIn.environment_specular_tex = deferredOut.environment_specular_tex;
        fusionIn.environment_only = !fuseGI;
        if (!editor_mode_ && fuseGI) fusionIn.required_diffuse = play_diffuse_;
        fusionIn.primary_input_rg = deferredOut.deferred_output_rg;
        fusionIn.primary_input_tex = deferredOut.deferred_output_tex;
        fusionIn.ssgi_rg = ssgiOut.ssgi_output;
        fusionIn.ssgi_tex = handles::INVALID_RESOURCE; // RG-resolved inside module
        fusionIn.ddgi_rg = giOut.gi_output_rg;
        fusionIn.ddgi_tex = giOut.gi_output_tex;
        fusionIn.spgi_rg = spgiOut.gi_output;
        fusionIn.spgi_tex = handles::INVALID_RESOURCE; // RG-resolved inside module
        fusionIn.spgi_pass = screen_probe_pass_.get();
        fusionIn.gbuffer_albedo = gpuDraw.GetGBufferAlbedo();
        fusionIn.ssao_rg = ssaoOut.ssao_output;
        fusionIn.ssao_tex = useSSAO ? ssao_pass_->GetFilterTexture() : black_texture_;
        if (!editor_mode_ && fuseGI && lumen::UseDepthUpsample(device_->GetPlatform(), settings_.lumen))
            fusionIn.receiver_depth = gpuDraw.GetGBufferDepthSampleable();
        fusionIn.ssr_rg = ssrOut.outputColor;
        fusionIn.ssr_tex = handles::INVALID_RESOURCE;  // RG-resolved inside module
        fusionIn.gbuffer_orm = gpuDraw.GetGBufferORM();
        fusionIn.ddgi_specular_rg = giOut.gi_specular_rg;
        fusionIn.ddgi_specular_tex = giOut.gi_specular_tex;
        fusionIn.volume_scatter_rg = volumeOut.volume_scatter;
        fusionIn.volume_scatter_tex = handles::INVALID_RESOURCE; // RG-resolved inside module
        // sun-audit P1: GI_LADDER_DUMP 能量台账输入（vis 半分辨率 R8 + invVP）
        fusionIn.shadow_vis_tex = shadowOut.shadow_visibility_tex;
        fusionIn.inv_view_projection = Inverse(proj_matrix_ * view_matrix_);
        fusionIn.current_buffer_index = cbIdx;
        fusionIn.frame_index = static_cast<u32>(frameCount_);
        fusionIn.render_width = render_width_;
        fusionIn.render_height = render_height_;
        fusionIn.black_texture = black_texture_;
        // WRC 计划 Stream C1（Fusion 档位化）：High/Ultra（use_screen_probes）
        // 像素只读 SPGI，Medium 只读 DDGI——档位结构不变，见 FusionInputs 注释。
        fusionIn.pixel_gi_spgi_only = settings_.lumen.axes.use_screen_probes;

        // [REFL R4/R5] 屏幕外 specular 兜底：SSR composite 之后、fusion 之前。
        if (!fusionIn.environment_only && refl_specular_pass_ && refl_specular_pass_->IsInitialized()) {
            lumen::ReflSpecularTracePass::FrameData reflIn{};
            reflIn.depth_rg = gbufferDepthRG;
            reflIn.albedo_rg = gbufferAlbedoRG;
            reflIn.depth = gpuDraw.GetGBufferDepthSampleable();
            reflIn.albedo = gpuDraw.GetGBufferAlbedo();
            reflIn.orm = gpuDraw.GetGBufferORM();
            reflIn.ssr_rg = ssrOut.outputColor;
            reflIn.normal = gpuDraw.GetGBufferNormal();
            reflIn.inv_view_proj = Inverse(proj_matrix_ * view_matrix_);
            reflIn.camera_pos = camera_position_;
            reflIn.width = render_width_;
            reflIn.height = render_height_;
            if (surface_cache_pass_ && surface_cache_pass_->IsInitialized()) {
                reflIn.sc = surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_));
            }
            if (wrc_volume_count_ > 0 && wrc_volumes_[0] && wrc_volumes_[0]->IsInitialized()) {
                reflIn.wrc = wrc_volumes_[0]->GetCacheView(static_cast<u32>(frameCount_));
                reflIn.ray_max_distance = wrc_volumes_[0]->GetParams().ray_max_distance;
            }
            if (offline_sdf_texture_ != handles::INVALID_RESOURCE && offline_sdf_resolution_ > 0) {
                reflIn.offline_sdf = offline_sdf_texture_;
                reflIn.offline_sdf_origin = offline_sdf_origin_;
                reflIn.offline_sdf_extent = offline_sdf_extent_;
                reflIn.offline_sdf_resolution = offline_sdf_resolution_;
                reflIn.signed_sdf = offline_sdf_signed_;
            }
            reflIn.sky_color = worldLights.procedural_sky_scale;
            reflIn.sky_tier = lumen::WRCSkyTier();
            reflIn.probe_mode = ReflProbeEnabled();
            fusionIn.refl_specular_rg = refl_specular_pass_->AddPass(
                graph, reflIn, static_cast<u32>(frameCount_));
            fusionIn.refl_specular_tex = refl_specular_pass_->GetOutputTex(
                static_cast<u32>(frameCount_));
        }

        if (world_bounce_reference_.IsEnabled() && surface_cache_pass_)
            world_bounce_reference_.AddPass(graph,fusionIn,worldLights,surface_cache_pass_->GetCacheView(frameCount_),
                surface_cache_pass_->GetNormalAtlas(),gpuDraw.GetGBufferDepthSampleable(),gpuDraw.GetGBufferNormal(),
                gbufferInRG ? gbufferDepthRG : graph.ImportResource("GBufferDepth_DL",gpuDraw.GetGBufferDepthSampleable()),
                gbufferInRG ? gbufferNormalRG : graph.ImportResource("GBufferNormal_DL",gpuDraw.GetGBufferNormal()),
                scLightingRG,[&gpuDraw,frame=static_cast<u32>(frameCount_)](math::v2& jitter) {
                    return gpuDraw.GetLastRasterJitterNDC(frame,jitter);
                });
        fusionOut = fusion_module_->AddPasses(graph, fusionIn);
    }

    // Lightmap 独立消费级。默认（互斥，v4）：Lumen 区缺席，底图 = deferred
    // 直射输出，lightmap 像素叠加烘焙间接辐照度（v3 架构轮：final = base +
    // albedo·E_ind/π·gain，albedo = GBuffer 反照率——纹理细节/直射阴影走
    // 实时链）。PRIMAL_LIGHTMAP_COEXIST=1（并存诊断）：底图 = fusion 输出。
    // 无页/无实体时 AddCompositePass 返回无效句柄（零影响）。
    RGResourceHandle lightmapOutRG;
    if (lightmap_module_) {
        LightmapModule::FrameInputs lmComp;
        lmComp.frame_index = static_cast<u32>(frameCount_);
        lmComp.render_width = render_width_;
        lmComp.render_height = render_height_;
        // v3 albedo 调制输入：GBuffer 反照率（物理句柄 + RG 读声明用句柄；
        // rg 无效（非 RG GBuffer 路径）时按 deferred 同款名导入）。
        lmComp.gbuffer_albedo_tex = gpuDraw.GetGBufferAlbedo();
        lmComp.gbuffer_albedo_rg = gbufferAlbedoRG.IsValid()
            ? gbufferAlbedoRG
            : graph.ImportResource("GBufferAlbedo_LM", gpuDraw.GetGBufferAlbedo());
        if (lmMutex) {
            lmComp.scene_color_tex = deferredOut.deferred_output_tex;
            lightmapOutRG = lightmap_module_->AddCompositePass(graph, lmComp,
                                                               deferredOut.deferred_output_rg);
        } else if (fusionOut.output_tex != rhi::handles::INVALID_RESOURCE) {
            lmComp.scene_color_tex = fusionOut.output_tex;
            lightmapOutRG = lightmap_module_->AddCompositePass(graph, lmComp,
                                                               fusionOut.output_rg);
        }
    }

    // ========================================================================
    // Step 10.5: PostProcess — TAA + Bloom + ToneMapping
    // ========================================================================
    // TAA resolves the jittered HDR (from GPUDrivenDraw vertex shader jitter)
    // into clean HDR using velocity-based reprojection + YCoCg variance clip.
    // Bloom extracts bright areas and blurs them for soft glow. ToneMapping
    // converts HDR→LDR (ACES) and composites Bloom + AO + SSGI.
    // Order: TAA (on jittered HDR) → Bloom → ToneMapping.
    RGResourceHandle postProcessInputRG;
    if (lightmapOutRG.IsValid()) {
        postProcessInputRG = lightmapOutRG;
    } else if (fusionOut.output_tex != handles::INVALID_RESOURCE) {
        postProcessInputRG = fusionOut.output_rg;
    } else if (deferredOut.deferred_output_rg.IsValid()) {
        postProcessInputRG = deferredOut.deferred_output_rg;
    }
    if (fluid_render_pass_ && fluid_render_pass_->IsInitialized() && postProcessInputRG.IsValid()) {
        fluid::FluidInputs fluidIn;
        fluidIn.frame_index = cbIdx;
        fluidIn.view_matrix = view_matrix_;
        fluidIn.proj_matrix = proj_matrix_;
        fluidIn.camera_position = camera_position_;
        fluidIn.scene_color = postProcessInputRG;
        fluidIn.gbuffer_depth = gbufferInRG ? gbufferDepthRG
            : graph.ImportResource("GBufferDepth_Fluid", gpuDraw.GetGBufferDepthSampleable());
        fluidIn.width = render_width_;
        fluidIn.height = render_height_;
        fluidOut = fluid_render_pass_->AddPass(graph, fluidIn);
        if (fluidOut.valid) postProcessInputRG = fluidOut.fluid_color;
    }

    // The production Player path is deferred and does not execute the editor
    // ForwardSceneRenderer::Render function. Draw its borrowed ocean mesh here
    // into the same HDR color/depth pair used by the particle-fluid composite.
    // This preserves GPU-driven opaque geometry (including the float body) and
    // lets the water depth-test against the scene rather than replacing it.
    if (forward_renderer_ &&
        (forward_renderer_->HasOceanMesh() || forward_renderer_->HasLiquidMesh()) &&
        postProcessInputRG.IsValid()) {
        struct OceanPassData {
            RGResourceHandle color;
            RGResourceHandle depth;
            u32 frame_index;
            u32 width;
            u32 height;
            math::m4x4 view;
            math::m4x4 proj;
            math::v3 camera;
            double seconds;
        };
        const RGResourceHandle oceanColor = postProcessInputRG;
        const RGResourceHandle oceanDepth = gbufferInRG ? gbufferDepthRG
            : graph.ImportResource("OceanSurface_GBufferDepth", gpuDraw.GetGBufferDepthSampleable(),
                                   ResourceState::DepthStencil);
        graph.AddPass<OceanPassData>(
            "OceanSurface",
            RGPassType::Graphics,
            RGPassCategory::Lighting,
            [=](OceanPassData& data, RenderGraphBuilder& builder) {
                builder.Read(oceanColor, ResourceState::RenderTarget);
                builder.Write(oceanColor, ResourceState::RenderTarget);
                builder.Read(oceanDepth, ResourceState::DepthStencil);
                data.color = oceanColor;
                data.depth = oceanDepth;
                data.frame_index = cbIdx;
                data.width = render_width_;
                data.height = render_height_;
                data.view = view_matrix_;
                data.proj = proj_matrix_;
                data.camera = camera_position_;
                data.seconds = forward_renderer_->OceanSeconds(cbIdx);
            },
            [this](const OceanPassData& data, RenderGraphContext& ctx) {
                if (!ctx.graph || !ctx.cmdBuffer) return;
                auto* colorResource = ctx.graph->GetResource(data.color);
                auto* depthResource = ctx.graph->GetResource(data.depth);
                if (!colorResource || !depthResource) return;
                forward_renderer_->RenderOceanToTarget(
                    ctx.cmdBuffer, colorResource->GetPhysicalHandle(),
                    depthResource->GetPhysicalHandle(), data.frame_index,
                    data.view, data.proj, data.camera, data.seconds,
                    data.width, data.height);
            });
    }

    // ========================================================================
    // Step 10.45: Planar reflection composite (optional, both platforms)
    // ========================================================================
    // Mirror quad blended over the HDR frame BEFORE TAA so the reflection is
    // temporally resolved together with the scene.
    if (reflection_module_ && reflection_module_->IsEnabled() && postProcessInputRG.IsValid() &&
        scene_snapshot_) {
        PlanarReflectionInputs reflIn;
        reflIn.scene_snapshot = scene_snapshot_.get();
        reflIn.scene_depth = gbufferDepthRG.IsValid() ? gbufferDepthRG :
            graph.ImportResource("TAA_CanonicalDepth", gpuDraw.GetGBufferDepthSampleable());
        reflIn.view_matrix = view_matrix_;
        reflIn.proj_matrix = proj_matrix_;
        reflIn.camera_position = camera_position_;
        math::v3 mLDir = Normalize(settings_.lighting.light_direction);
        reflIn.light_dir = math::v4{-mLDir.x, -mLDir.y, -mLDir.z, 0.0f};  // TO light
        reflIn.light_color = settings_.lighting.light_color;
        reflIn.current_buffer_index = cbIdx;
        reflection_module_->AddPasses(graph, postProcessInputRG, reflIn);
    }

    // Fusion returns linear HDR even on Metal without world lights. A lightmap
    // in exclusive mode consumes deferred color directly and bypasses Fusion.
    const bool linearHDR = world_lights_enabled_ ||
        (fusionOut.output_tex != handles::INVALID_RESOURCE && !(lightmapOutRG.IsValid() && lmMutex));
    PostProcess::ToneMappingPassData toneOut;
    RGResourceHandle taaResolvedColor; // TONE_OFF 时 FinalBlit 的回退输入
    if (postProcessInputRG.IsValid()) {
        // TAA will resolve the frame — enable the sub-pixel jitter injection.
        // T4.6.5 followup: TAAPass now has working SPIR-V (Vulkan) + MSL (Metal)
        // shaders, triple-buffered history with resize handling, so jitter is
        // safe to enable on both platforms.
        // [2026-10-21 §19 后处理消融] TAA_OFF=1：跳过 TAA（jitter 同关），
        // 后处理链退化为 composite→(bloom)→tonemap——与 RWCB 路径的既有
        // TAA_OFF 分支同语义（逐级消融归因矩阵旋钮）。
        const bool taaOffMain = std::getenv("TAA_OFF") != nullptr;
        gpuDraw.SetJitterEnabled(taa_jitter_enabled_ && !taaOffMain && !fluid_preview_studio_);
        // TAA — velocity from GBuffer MRT (NDC-space, matches TAA.comp expectation).
        auto velTAA = graph.ImportResource("GBufferVelocity_TAA", gpuDraw.GetGBufferVelocity());
        // Depth reprojection: curr/prev depth + view-projection pair. Active on
        // Vulkan/Metal once the first depth-history store has completed; until
        // then (or when history is invalid) AddTAAPass keeps the velocity path.
        PostProcess::TAADepthInputs taaDepth;
        PostProcess::TAADepthInputs* taaDepthPtr = nullptr;
        if (device_->GetPlatform() == RHIPlatform::Vulkan ||
            device_->GetPlatform() == RHIPlatform::D3D12 || device_->GetPlatform() == RHIPlatform::Metal) {
            taaDepth.require_raster_jitter = true;
            taaDepth.currDepth = gpuDraw.GetGBufferDepthSampleable();
            taaDepth.current_depth_rg = gbufferDepthRG.IsValid() ? gbufferDepthRG :
                graph.ImportResource("TAA_CanonicalDepth",taaDepth.currDepth);
            taaDepth.raster_jitter_provider = [&gpuDraw,frame=static_cast<u32>(frameCount_)](math::v2& j) {
                return gpuDraw.GetLastRasterJitterNDC(frame,j);
            };
            taaDepthPtr = &taaDepth;
        }
        {
            const auto prevDepth = depth_history_
                ? depth_history_->GetPreviousFrameDepth(static_cast<u32>(frameCount_))
                : nanite::DepthHistoryManager::DepthBuffer{};
            if (has_prev_taa_view_proj_ && prevDepth.is_valid &&
                prevDepth.texture != handles::INVALID_RESOURCE &&
                gpuDraw.GetGBufferDepthSampleable() != handles::INVALID_RESOURCE) {
                const math::m4x4 currVP = proj_matrix_ * view_matrix_;
                taaDepth.currDepth = gpuDraw.GetGBufferDepthSampleable();
                taaDepth.prevDepth = prevDepth.texture;
                taaDepth.previous_depth_frame = prevDepth.frame_index;
                taaDepth.currInvViewProj = Inverse(currVP);
                taaDepth.prevViewProj = prev_taa_view_proj_;
                taaDepthPtr = &taaDepth;
            }
        }
        RGResourceHandle hdrClean;
        if (taaOffMain) {
            hdrClean = postProcessInputRG;  // TAA_OFF：旁路累积，直读链上输入
        } else {
            auto taaOut = PostProcess::AddTAAPass(graph, postProcessInputRG, velTAA,
                render_width_, render_height_, static_cast<u32>(frameCount_), taaDepthPtr, !fluid_preview_studio_, settings_.taa);
            hdrClean = taaOut.output;
        }
        taaResolvedColor = hdrClean;

        // Bloom owns independent per-frame images (BloomPass.cpp), so it can
        // be enabled for the reference Vulkan HDR path without relying on the
        // transient pool's aliasing decisions.  Explicit env values remain an
        // A/B switch for captures and diagnostics.
        const auto bloom = BloomInput(graph, hdrClean, cbIdx, black_texture_);

        // FusionIndirect has already applied AO and blended SSGI/DDGI/SPGI.
        // Do not feed AO/SSGI to ToneMapping again or the legacy post-process
        // composition path will count them a second time.
        const bool giAlreadyComposited = fusionOut.output_tex != handles::INVALID_RESOURCE;
        // TONE_OFF=1 诊断开关（同 TAA_OFF/BLOOM_OFF）：跳过 ToneMapping，
        // FinalBlit 回退直读 hdrClean。
        toneOut = std::getenv("TONE_OFF")
            ? PostProcess::ToneMappingPassData{}
            : PostProcess::AddToneMappingPass(
                graph,
                hdrClean,                 // TAA-resolved HDR scene color
                bloom,
                giAlreadyComposited ? RGResourceHandle{} : ssaoOut.ssao_output,
                giAlreadyComposited ? RGResourceHandle{} : ssgiOut.ssgi_output,
                velTAA,                   // velocity
                static_cast<u32>(frameCount_), -1.0f, linearHDR);  // sun-audit P3: 绝对帧号（fi 取模不变），[ToneAdapt] 采样用
    }

    if (ShouldLogSunContract()) {
        LogSunContract(viewportLighting, view_matrix_, proj_matrix_,
                       GatherSunContractSizes(settings_, render_width_, render_height_,
                                              &shadowOut, surface_cache_pass_.get(),
                                              static_cast<u32>(frameCount_),
                                              ddgi_pass_.get()),
                       static_cast<u32>(frameCount_), linearHDR,
                       world_lights_enabled_ ? &worldLights : nullptr, world_light_records_);
    }

    // ========================================================================
    // Step 10.55 (sun-audit P1 第二层): SC atlas card-space 定点读回
    // ========================================================================
    {
        struct ScLadderHit {
            u32 res = 0, ox = 0, oy = 0, axis = 0, dir = 0;
            float cx = 0, cy = 0, cz = 0;
            float u = 0, v = 0;   // 查询点在卡片内的归一坐标
            rhi::ResourceHandle buf{handles::INVALID_RESOURCE};
        };
        static std::vector<ScLadderHit> scLadderHits;
        static bool scLadderDone = false;

        // ② frame 382：映射打印（fence 已由 BeginFrame 等待，2 帧前拷贝完成）
        if (scLadderDone && !scLadderHits.empty() && frameCount_ == 382) {
            auto f16 = [](u16 h) {
                const u32 sign = (h >> 15) & 1u, ex = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
                if (ex == 0u) return 0.0f;
                u32 bits = (sign << 31) | ((ex + 112u) << 23) | (mant << 13);
                float f; std::memcpy(&f, &bits, 4); return f;
            };
            double bestMax = 0.0;
            for (auto& h : scLadderHits) {
                if (h.buf == handles::INVALID_RESOURCE) continue;
                const u64 bytes = u64(h.res) * h.res * 8;
                const u16* t = static_cast<const u16*>(device_->MapBuffer(h.buf, 0, bytes));
                if (!t) { device_->DestroyBuffer(h.buf); h.buf = handles::INVALID_RESOURCE; continue; }
                double sum = 0.0; float mx = 0.0f; u64 n = 0;
                float mr = 0, mg = 0, mb = 0;
                for (u32 y = 0; y < h.res; y += 2) {
                    for (u32 x = 0; x < h.res; x += 2) {
                        const u16* p = t + ((size_t)y * h.res + x) * 4;
                        const float r = f16(p[0]), g = f16(p[1]), b = f16(p[2]);
                        if (std::isnan(r)) continue;
                        const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        sum += lum; ++n;
                        if (lum > mx) { mx = lum; mr = r; mg = g; mb = b; }
                    }
                }
                // 查询点 (u,v) 处的定点纹素（3×3 邻域均值）
                const u32 tx = std::min(h.res - 1u, u32(h.u * h.res));
                const u32 ty = std::min(h.res - 1u, u32(h.v * h.res));
                double tsum = 0.0; float tmax = 0.0f; u32 tn = 0;
                float tr = 0, tg = 0, tb = 0;
                for (int oy2 = -1; oy2 <= 1; ++oy2) {
                    for (int ox2 = -1; ox2 <= 1; ++ox2) {
                        const int px = int(tx) + ox2, py = int(ty) + oy2;
                        if (px < 0 || py < 0 || px >= int(h.res) || py >= int(h.res)) continue;
                        const u16* p = t + ((size_t)py * h.res + px) * 4;
                        const float r = f16(p[0]), g = f16(p[1]), b = f16(p[2]);
                        if (std::isnan(r)) continue;
                        const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        tsum += lum; ++tn;
                        if (lum > tmax) { tmax = lum; tr = r; tg = g; tb = b; }
                    }
                }
                device_->UnmapBuffer(h.buf);
                device_->DestroyBuffer(h.buf);
                h.buf = handles::INVALID_RESOURCE;
                const double mean = n ? sum / n : 0.0;
                const double texelLum = tn ? tsum / tn : 0.0;
                bestMax = std::max(bestMax, double(mx));
                const char* axn = h.axis == 0 ? "X" : (h.axis == 1 ? "Y" : "Z");
                std::fprintf(stderr,
                    "[SCLadder] card axis=%s dir=%u res=%u atlas=(%u,%u) world=(%.2f,%.2f,%.2f) "
                    "queryUV=(%.2f,%.2f) texel_lum=%.4f maxTexel=(%.3f,%.3f,%.3f) "
                    "card_mean_lum=%.4f card_max_lum=%.4f\n",
                    axn, h.dir, h.res, h.ox, h.oy, h.cx, h.cy, h.cz,
                    h.u, h.v, texelLum, tr, tg, tb, mean, mx);
            }
            const char* verdict = bestMax >= 0.5 ? "sc_source_lit(A-excluded)"
                                : (bestMax < 0.1 ? "sc_source_dark" : "sc_source_dim");
            std::fprintf(stderr,
                "[SCLadderVerdict] best_card_max_lum=%.4f -> %s | "
                "若 sc_source_lit 且 GI_LADDER 判 A：命中/方向错（查卡片深度、SDF 覆盖）；"
                "若 sc_source_dark：查太阳方向/阴影/材质（SC 源面已暗）\n",
                bestMax, verdict);
            scLadderHits.clear();
        }

        // ① frame 380：CPU 卡片查找（与 SurfaceCacheCapture/LightEval 同一 uv
        // 约定）+ 记录卡片 rect 拷贝 pass。世界点 = 中央地面 ROI 中心视线 ∩
        // y=0 平面。
        if ([] { const char* v=std::getenv("GI_LADDER_DUMP"); return v && std::strcmp(v,"1")==0; }() && scLightingRG.IsValid() &&
            surface_cache_pass_ && frameCount_ == 380 && !scLadderDone) {
            const math::m4x4 invVP = Inverse(proj_matrix_ * view_matrix_);
            auto xform = [&invVP](float x, float y, float z, float out[4]) {
                const float xs[4] = {x, y, z, 1.0f};
                for (int rr = 0; rr < 4; ++rr) out[rr] = 0.0f;
                for (int cc = 0; cc < 4; ++cc)
                    for (int rr = 0; rr < 4; ++rr) out[rr] += math::elem(invVP, cc, rr) * xs[cc];
            };
            float n0[4], n1[4];
            xform(0.4727f * 2.0f - 1.0f, 1.0f - 2.0f * 0.9167f, 0.0f, n0);
            xform(0.4727f * 2.0f - 1.0f, 1.0f - 2.0f * 0.9167f, 1.0f, n1);
            const math::v3 p0{n0[0] / std::max(n0[3], 1e-6f), n0[1] / std::max(n0[3], 1e-6f), n0[2] / std::max(n0[3], 1e-6f)};
            const math::v3 p1{n1[0] / std::max(n1[3], 1e-6f), n1[1] / std::max(n1[3], 1e-6f), n1[2] / std::max(n1[3], 1e-6f)};
            math::v3 query{0.0f, 0.0f, 0.0f};
            if (std::abs(p1.y - p0.y) > 1e-5f) {
                const float t = (0.0f - p0.y) / (p1.y - p0.y);
                if (t > 0.0f) {
                    query.x = p0.x + (p1.x - p0.x) * t;
                    query.y = 0.0f;
                    query.z = p0.z + (p1.z - p0.z) * t;
                }
            }
            // GI_LADDER_QUERY=x,y,z：覆盖查询点（如直射光区旁的墙面/布料，
            // 审计分支"靠近直射区的表面是否收到 bounce"的定点测量）。
            if (const char* q = std::getenv("GI_LADDER_QUERY")) {
                float qx, qy, qz;
                if (std::sscanf(q, "%f,%f,%f", &qx, &qy, &qz) == 3) {
                    query = math::v3{qx, qy, qz};
                    std::fprintf(stderr, "[SCLadder] query overridden by GI_LADDER_QUERY=%s\n", q);
                }
            }
            // GI_LADDER_QUERY=x,y,z：覆盖查询点（如直射光区旁的墙面/布料，
            // 审计分支"靠近直射区的表面是否收到 bounce"的定点测量）。
            if (const char* q = std::getenv("GI_LADDER_QUERY")) {
                float qx, qy, qz;
                if (std::sscanf(q, "%f,%f,%f", &qx, &qy, &qz) == 3) {
                    query = math::v3{qx, qy, qz};
                    std::fprintf(stderr, "[SCLadder] query overridden by GI_LADDER_QUERY=%s\n", q);
                }
            }
            std::fprintf(stderr,
                "[SCLadder] query world point = (%.3f, %.3f, %.3f) (ROI 中心视线 ∩ y=0)\n",
                query.x, query.y, query.z);

            const auto& cards = surface_cache_pass_->GetCardGenerator().GetCards();
            // 容差匹配：AABB 外 0.75u 内也算命中（墙面/布面是薄板，空中
            // 查询点贴面偏移可命中），按 AABB 距离升序取最近 4 张。
            constexpr float kMatchTol = 0.75f;
            struct RankedCard { float dist; float vol; const lumen::SurfaceCacheCard* p; };
            std::vector<RankedCard> ranked;
            for (const auto& card : cards) {
                const float cx = card.center.x, cy = card.center.y, cz = card.center.z;
                const float ex = card.extent.x, ey = card.extent.y, ez = card.extent.z;
                const float dx = std::max(std::abs(query.x - cx) - ex, 0.0f);
                const float dy = std::max(std::abs(query.y - cy) - ey, 0.0f);
                const float dz = std::max(std::abs(query.z - cz) - ez, 0.0f);
                const float dist = std::sqrt(dx*dx + dy*dy + dz*dz);
                if (dist <= kMatchTol) ranked.push_back({dist, ex * ey * ez, &card});
            }
            // 同距离时优先更小体积的卡片（贴墙/贴面薄板优先于庭院级巨卡）。
            // 比较器只用元素自身字段（std::sort 的枢轴临时副本上 &e-data()
            // 会越界——上一版UB）。
            std::sort(ranked.begin(), ranked.end(), [](const RankedCard& a, const RankedCard& b) {
                if (a.dist != b.dist) return a.dist < b.dist;
                return a.vol < b.vol;
            });
            for (const auto& rc : ranked) {
                const auto& [d, vol, pc] = rc;
                if (scLadderHits.size() >= 4) break;
                const auto& card = *pc;
                if (card.resolution == 0) continue;
                const float cx = card.center.x, cy = card.center.y, cz = card.center.z;
                const float ex = card.extent.x, ey = card.extent.y, ez = card.extent.z;
                const u32 axis = card.axis_direction & 0xFFu;
                const u32 dir = (card.axis_direction >> 8) & 0xFFu;
                float u = 0.0f, v = 0.0f;
                if (axis == 0) {
                    u = (query.y - cy) / (2.0f * ey) + 0.5f;
                    v = (query.z - cz) / (2.0f * ez) + 0.5f;
                } else if (axis == 1) {
                    u = (query.x - cx) / (2.0f * ex) + 0.5f;
                    v = (query.z - cz) / (2.0f * ez) + 0.5f;
                } else {
                    u = (query.x - cx) / (2.0f * ex) + 0.5f;
                    v = (query.y - cy) / (2.0f * ey) + 0.5f;
                }
                if (u <= 0.0f || u >= 1.0f || v <= 0.0f || v >= 1.0f) continue;
                ScLadderHit h;
                h.res = card.resolution; h.ox = card.atlas_offset_x; h.oy = card.atlas_offset_y;
                h.axis = axis; h.dir = dir; h.cx = cx; h.cy = cy; h.cz = cz;
                h.u = u; h.v = v;
                BufferDesc bd{};
                bd.size = u64(h.res) * h.res * 8;
                bd.bindFlags = (u32)BufferUsageFlags::TransferDst;
                bd.memoryUsage = GPUMemoryUsage::Readback;
                h.buf = device_->CreateBuffer(bd);
                if (h.buf != handles::INVALID_RESOURCE) scLadderHits.push_back(h);
            }
            scLadderDone = true;

            if (scLadderHits.empty()) {
                std::fprintf(stderr, "[SCLadder] no card AABB contains the query point\n");
            } else {
                struct SCLadderData { rhi::ResourceHandle atlas; };
                auto* hitsPtr = &scLadderHits;
                // atlas 物理句柄（三缓冲当前槽）；不通过 RG Read(CopySource)
                // 声明——与同帧其它 ShaderResource 读冲突会让 RG 状态解析
                // 死循环（实测 906% CPU 挂死）。改为 SideEffect pass + 主 cmd
                // 手动 SR→CopySource→SR 屏障（跟踪器在同一 CB 内解析）。
                const rhi::ResourceHandle atlasTex =
                    surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_)).lighting_atlas;
                graph.AddPass<SCLadderData>("SCLadderReadback",
                    rendergraph::RGPassType::Compute, rendergraph::RGPassCategory::Lighting,
                    [atlasTex](SCLadderData&, rendergraph::RenderGraphBuilder& builder) {
                        builder.SideEffect();
                    },
                    [atlasTex, hitsPtr](const SCLadderData&, rendergraph::RenderGraphContext& context) {
                        if (atlasTex == handles::INVALID_RESOURCE) return;
                        auto* cmd = context.cmdBuffer;
                        std::fprintf(stderr, "[SCLadder] readback pass executing, hits=%zu\n", hitsPtr->size());
                        ResourceBarrier toCopy{};
                        toCopy.resource = atlasTex;
                        toCopy.beforeState = ResourceState::ShaderResource;
                        toCopy.afterState = ResourceState::CopySource;
                        toCopy.subresource = 0xFFFFFFFF;
                        toCopy.queueFamily = 0xFFFFFFFF;
                        cmd->InsertBarrier(&toCopy, 1);
                        for (const auto& h : *hitsPtr) {
                            BufferTextureCopyRegion rr{};
                            rr.imageSubresource.layerCount = 1;
                            rr.imageOffset = {(int)h.ox, (int)h.oy, 0};
                            rr.imageExtent = {h.res, h.res, 1};
                            cmd->CopyTextureToBuffer(atlasTex, h.buf, &rr, 1);
                        }
                        ResourceBarrier toSR{};
                        toSR.resource = atlasTex;
                        toSR.beforeState = ResourceState::CopySource;
                        toSR.afterState = ResourceState::ShaderResource;
                        toSR.subresource = 0xFFFFFFFF;
                        toSR.queueFamily = 0xFFFFFFFF;
                        cmd->InsertBarrier(&toSR, 1);
                    });
            }
            }
        }

    // ========================================================================
    // Cel shading on the tone-mapped LDR frame: color quantization + depth
    // Sobel edges. Runs before the GeometryDebug overlay so debug colors stay
    // unquantized.
    RGResourceHandle postToonColor;
    if (toneOut.output.IsValid()) postToonColor = toneOut.output;
    if (toon_enabled_ && postToonColor.IsValid()) {
        auto toonDepth = graph.ImportResource("GBufferDepth_Toon", gpuDraw.GetGBufferDepthSampleable());
        auto toonNormal = graph.ImportResource("GBufferNormal_Toon", gpuDraw.GetGBufferNormal());
        auto toonOut = renderpass::AddToonPass(graph, postToonColor, toonDepth, toonNormal,
                                               toon_params_, cbIdx, render_width_, render_height_);
        if (toonOut.toonOutput.IsValid()) postToonColor = toonOut.toonOutput;
    }

    // ========================================================================
    // Step 10.7: Geometry debug overlay (optional, both platforms)
    // ========================================================================
    // Meshlet / SDF-slice / vector-field / voxel visualizations blended onto
    // the tone-mapped frame. Debug pipelines lazy-init on the first enabled
    // frame; view comes from the Render()/RenderWithCommandBuffer() argument.
    if (!strict_debug_capture_ && geometry_debug_settings_.enable && frame_view_ && postToonColor.IsValid()) {
        auto gbufferDepthGD = graph.ImportResource("GBufferDepth_GeometryDebug",
                                                   gpuDraw.GetGBufferDepthSampleable());
        AddGeometryDebugPass(graph, postToonColor, gbufferDepthGD,
                             *frame_view_, &geometry_debug_settings_);
    }

    // ========================================================================
    // Step 11: Final Blit → BackBuffer
    //         (or SDF Visualization if toggled on)
    // ========================================================================

    // Output node of whatever produced the final LDR image (blit or SDF viz);
    // the probe-sphere overlay must chain after it for RG ordering.
    RGResourceHandle finalOutputNode{};

    // ---- Pass Debug View：源解析（视图激活且目标可用时替换 Step 11 输出）----
    // 解析失败（pass 未启用/内容未就绪）回退正常链并只提示一次。
    bool passDebugActive = false;
    RGResourceHandle pdSource{}, pdId{}, pdDepth{};
    ResourceHandle pdInstances{handles::INVALID_RESOURCE};
    ResourceHandle pdAuxBuffer{handles::INVALID_RESOURCE};
    u32 pdAuxCount = 0;
    if (debug_view_ != static_cast<u32>(PassDebugView::Off) &&
        pass_debug_view_module_ && pass_debug_view_module_->IsInitialized()) {
        passDebugActive = ResolvePassDebugViewSource(graph, cbIdx, deferredOut, fusionOut, fuseGI,
                                                     pdSource, pdId, pdDepth, pdInstances,
                                                     pdAuxBuffer, pdAuxCount);
        if (!passDebugActive && !debug_view_fallback_warned_) {
            debug_view_fallback_warned_ = true;
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[Pipeline] PassDebugView '" << GetPassDebugViewName(debug_view_)
                << "' target unavailable this frame — falling back to FinalBlit" << std::endl;
        }
    }

    if (passDebugActive) {
        PassDebugViewInputs dvIn;
        dvIn.source_rg = pdSource;
        dvIn.id_rg = pdId;
        dvIn.depth_rg = pdDepth;
        dvIn.instance_buffer = pdInstances;
        dvIn.aux_buffer = pdAuxBuffer;
        dvIn.aux_count = pdAuxCount;
        dvIn.backbuffer_rg = graph.ImportResource("BackBuffer", backBuffer);
        dvIn.current_buffer_index = cbIdx;
        dvIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
        dvIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
        dvIn.view = static_cast<PassDebugView>(debug_view_);
        if (strict_debug_capture_) dvIn.draw_recorded = &debug_view_drawn_;
        dvIn.inv_view_proj = proj_matrix_ * view_matrix_;  // 保留（反投影诊断用）
        dvIn.proj = proj_matrix_;
        // 近远平面：引擎约定 0.1/1000（SSAOFilter.metal 同值）； Depth 视图线性化用。
        dvIn.near_plane = 0.1f;
        dvIn.far_plane = 1000.0f;
                dvIn.instance_count = nanite::GPUDrivenDrawPipeline::Get().GetMergedInstanceCount();
                dvIn.output_format = current_output_format_;
                pass_debug_view_module_->AddPass(graph, dvIn);
        finalOutputNode = dvIn.backbuffer_rg;
    } else if (!strict_debug_capture_ && sdf_visualization_enabled_ && sdf_viz_module_ && sdf_viz_module_->IsInitialized()) {
        // SDF visualization replaces the normal scene output.
        SDFVisualizationInputs vizIn;
        vizIn.backbuffer_rg = graph.ImportResource("BackBuffer", backBuffer);
        vizIn.current_buffer_index = cbIdx;
        vizIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
        vizIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
        vizIn.camera_position = { camera_position_.x, camera_position_.y,
                                  camera_position_.z, 0.0f };
        vizIn.view_matrix = view_matrix_;
        vizIn.proj_matrix = proj_matrix_;
        vizIn.light_direction = { settings_.lighting.light_direction.x,
                                  settings_.lighting.light_direction.y,
                                  settings_.lighting.light_direction.z, 0.0f };
        vizIn.light_intensity = 3.0f;
        // Use offline SDF if available; otherwise fall back to GlobalSDF cascades.
        if (has_offline_sdf_) {
            vizIn.use_offline_sdf = true;
            vizIn.offline_sdf_texture = offline_sdf_texture_;
            vizIn.offline_sdf_origin = offline_sdf_origin_;
            vizIn.offline_sdf_extent = offline_sdf_extent_;
            vizIn.offline_sdf_resolution = offline_sdf_resolution_;
        }
        sdf_viz_module_->AddPass(graph, vizIn);
    } else if (!strict_debug_capture_ && neural_debug_enabled_ && neural_debug_module_ &&
               neural_debug_module_->IsInitialized()) {
        // M0 神经渲染 debug 视图：左半屏 MLP 推理重建，右半屏 GT 参考函数。
        NeuralDebugInputs ndIn;
        ndIn.backbuffer_rg = graph.ImportResource("BackBuffer", backBuffer);
        ndIn.current_buffer_index = cbIdx;
        ndIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
        ndIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
        neural_debug_module_->AddPass(graph, ndIn);
    } else if (final_blit_module_) {
        FinalBlitInputs blitIn;
        // Prefer the tone-mapped LDR output (Toon-processed when enabled);
        // fall back to HDR composite if PostProcess was skipped (e.g. no valid
        // input texture this frame). 只决定 RG 句柄，物理句柄由 FinalBlit 在
        // exec 时解析（同 RWCB 路径的说明）。
        if (postToonColor.IsValid()) {
            blitIn.input_rg = postToonColor;
        }
        // TONE_OFF 诊断路径：ToneMapping 被跳过时直读 TAA 解析后的 HDR。
        if (!blitIn.input_rg.IsValid() && taaResolvedColor.IsValid()) {
            blitIn.input_rg = taaResolvedColor;
        }
        if (!blitIn.input_rg.IsValid() &&
            fusionOut.output_tex != handles::INVALID_RESOURCE) {
            blitIn.input_rg = fusionOut.output_rg;
            blitIn.input_tex = fusionOut.output_tex;
        }
        if (!blitIn.input_rg.IsValid() &&
            deferredOut.deferred_output_tex != handles::INVALID_RESOURCE) {
            blitIn.input_rg = deferredOut.deferred_output_rg;
            blitIn.input_tex = deferredOut.deferred_output_tex;
        }
        if (BlitRawLightingDebug(device_->GetPlatform(), world_lights_enabled_)) {
            blitIn.input_rg = deferredOut.deferred_output_rg;
            blitIn.input_tex = deferredOut.deferred_output_tex;
        }
        blitIn.output_format = current_output_format_;
        blitIn.backbuffer_rg = graph.ImportResource("BackBuffer", backBuffer);
        blitIn.current_buffer_index = cbIdx;
        blitIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
        blitIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
        // R2.1 神经帧生成：回读当帧 blit 输入 + 上传上轮插值结果；
        // present 开启且插值帧就绪时 FinalBlit 换源为插值纹理。
        if (!strict_debug_capture_ && neural_framegen_module_ && neural_framegen_module_->IsInitialized()) {
            NeuralFrameGenInputs fgIn;
            fgIn.blit_input = blitIn.input_rg;
            fgIn.render_width = blitIn.render_width;
            fgIn.render_height = blitIn.render_height;
            fgIn.current_buffer_index = cbIdx;
            fgIn.present_interpolated = framegen_present_;
            fgIn.camera_cut = camera_cut_this_frame_;
            const auto candidate = neural_framegen_module_->AddPass(graph, fgIn);
            if (candidate.IsValid()) {
                blitIn.input_rg = candidate;
                blitIn.input_tex = handles::INVALID_RESOURCE;
            }
        }
        finalOutputNode = blitIn.backbuffer_rg;
        final_blit_module_->AddPass(graph, blitIn);
    }

    // M8/T8.5: probe sphere overlay — after the tonemapped blit so spheres
    // composite over the final LDR image, depth-occluded by the gbuffer.
    if (!strict_debug_capture_ && probe_sphere_debug_ && probe_sphere_module_ && probe_sphere_module_->IsInitialized() &&
        ddgi_pass_ && ddgi_pass_->IsInitialized()) {
        const auto& vol = ddgi_pass_->GetVolumeData();
        const u32 probeCount = vol.ProbeCountTotal;
        if (probeCount > 0) {
            DebugProbeSphereInputs psIn;
            psIn.backbuffer_rg = graph.ImportResource("BackBuffer_ProbeSphere", backBuffer);
            psIn.blit_output_rg = finalOutputNode;
            psIn.current_buffer_index = cbIdx;
            psIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
            psIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
            psIn.view_matrix = view_matrix_;
            psIn.proj_matrix = proj_matrix_;
            psIn.camera_position = {camera_position_.x, camera_position_.y,
                                    camera_position_.z, 0.0f};
            math::v3 toLight = -Normalize(settings_.lighting.light_direction);
            psIn.sun_dir = {toLight.x, toLight.y, toLight.z, 0.0f};
            psIn.probe_origin = {vol.ProbeOrigin.x, vol.ProbeOrigin.y,
                                 vol.ProbeOrigin.z};
            psIn.probe_counts[0] = ddgi_pass_->GetParams().probe_count_x;
            psIn.probe_counts[1] = ddgi_pass_->GetParams().probe_count_y;
            psIn.probe_counts[2] = ddgi_pass_->GetParams().probe_count_z;
            psIn.probe_count = probeCount;
            psIn.probe_spacing = ddgi_pass_->GetParams().probe_spacing;
            psIn.irradiance_buffer = ddgi_pass_->GetIrradianceBufferBySlot(cbIdx);  // 槽号（诊断可视化）
            // [④ 2026-09-21] moments（confidence/variance 数据源），同槽轮转。
            psIn.ddgi_depth_buffer = ddgi_pass_->GetDepthBufferBySlot(cbIdx);
            {   // [P0 调试] 一次性打印注入句柄
                static bool irrDumped = false;
                if (!irrDumped) {
                    irrDumped = true;
                    PRIMAL_LOG_STREAM(Error, "Render")
                        << "[ProbeSpheres] inject cbIdx=" << cbIdx
                        << " irrHandle=" << psIn.irradiance_buffer
                        << " slot0=" << ddgi_pass_->GetIrradianceBufferBySlot(0)
                        << " slot1=" << ddgi_pass_->GetIrradianceBufferBySlot(1) << std::endl;
                }
            }
            // B1 L3 遮挡：GBuffer 深度导入（唯一名——物理纹理与 Nanite 写入
            // 的同一张，RG 不感知复用；Metal 编码器边界同步处理转移）。
            auto& gpuDrawForDepth = nanite::GPUDrivenDrawPipeline::Get();
            psIn.depth_rg = graph.ImportResource("GBufferDepth_ProbeSpheres",
                                                 gpuDrawForDepth.GetGBufferDepthSampleable());
            psIn.depth_width = render_width_;
            psIn.depth_height = render_height_;
            // 2026-09-17 审计 §8.3：relocated origins CPU 读回（60 帧后到达，
            // 版本变化触发 VB 重建）→ 球体按 绿/黄/红/灰 状态着色。
            u32 originStateCount = 0, originStateVersion = 0;
            if (const math::v4* originStates =
                    ddgi_pass_->GetRelocatedOriginsCpu(originStateCount, originStateVersion)) {
                psIn.origin_states = originStates;
                psIn.origin_states_count = originStateCount;
                psIn.origin_states_version = originStateVersion;
            }
            probe_sphere_module_->AddPass(graph, psIn);
        }
        // NR transformer 段已移入 SPGI 块作用域内（spgiOut/spDepth/spNormal
        // 为块局部句柄，见上方 Step 9 收尾）。
    }

    // [WRC] WRC 探针球 overlay（PassDebugView WRC Probes 开关）：与 DDGI
    // variant 同构——球体复合在最终 LDR 之上、GBuffer 深度遮挡；数据源换
    // wrc_volumes_[0]（规则格 + 单缓冲 probe data，槽位无关）。
    if (!strict_debug_capture_ && wrc_probe_debug_ && probe_sphere_module_ && probe_sphere_module_->IsInitialized() &&
        probe_sphere_module_->HasWrcPipeline() &&
        wrc_volumes_[0] && wrc_volumes_[0]->IsInitialized()) {
        const auto& wrcParams = wrc_volumes_[0]->GetParams();
        const u32 wrcProbeCount = wrc_volumes_[0]->GetProbeCountTotal();
        if (wrcProbeCount > 0) {
            DebugProbeSphereInputs wpIn;
            wpIn.backbuffer_rg = graph.ImportResource("BackBuffer_WRCProbeSphere", backBuffer);
            wpIn.blit_output_rg = finalOutputNode;
            wpIn.current_buffer_index = cbIdx;
            wpIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
            wpIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
            wpIn.view_matrix = view_matrix_;
            wpIn.proj_matrix = proj_matrix_;
            wpIn.camera_position = {camera_position_.x, camera_position_.y,
                                    camera_position_.z, 0.0f};
            math::v3 toLightW = -Normalize(settings_.lighting.light_direction);
            wpIn.sun_dir = {toLightW.x, toLightW.y, toLightW.z, 0.0f};
            const math::v3 wrcOrigin = wrc_volumes_[0]->GetVolumeOrigin();
            wpIn.probe_origin = wrcOrigin;
            wpIn.probe_counts[0] = wrcParams.probe_count_x;
            wpIn.probe_counts[1] = wrcParams.probe_count_y;
            wpIn.probe_counts[2] = wrcParams.probe_count_z;
            wpIn.probe_count = wrcProbeCount;
            wpIn.probe_spacing = wrcParams.probe_spacing;
            wpIn.wrc_data_buffer = wrc_volumes_[0]->GetProbeDataBuffer();
            auto& gpuDrawForWrcDepth = nanite::GPUDrivenDrawPipeline::Get();
            wpIn.depth_rg = graph.ImportResource("GBufferDepth_WRCProbeSpheres",
                                                 gpuDrawForWrcDepth.GetGBufferDepthSampleable());
            wpIn.depth_width = render_width_;
            wpIn.depth_height = render_height_;
            probe_sphere_module_->AddPass(graph, wpIn);
        }
    }

    // runtime-ui S1：UI 叠在最终 LDR（及可选探针球）之上。
    if (!strict_debug_capture_ && ui_overlay_module_ && ui_overlay_module_->IsInitialized() && ui_overlay_module_->HasContent()) {
        UiOverlayInputs uiIn;
        uiIn.backbuffer_rg = graph.ImportResource("BackBuffer_UiOverlay", backBuffer);
        uiIn.blit_output_rg = finalOutputNode;
        uiIn.current_buffer_index = cbIdx;
        uiIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
        uiIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
        uiIn.output_format = current_output_format_;
        ui_overlay_module_->AddPass(graph, uiIn);
    }
    return true;
}

// ============================================================================
// RenderWithCommandBuffer (uses caller's pre-allocated CB — matches working pattern)
// ============================================================================


// ============================================================================
// R23（D3D12 黑帧分阶段定位）：离屏内容逐阶段统计 dump——env 门控，默认关。
//   PRIMAL_D3D12_BLACK_STAGE_DUMP=1            开启（仅 D3D12 平台生效）
//   PRIMAL_D3D12_BLACK_STAGE_FRAME=<N>         目标帧（默认 350）
// dump 发生在 N+1 帧的 RWCB 入口：目标帧的提交已在帧 fence 上完成
//（BeginFrame 等待过），G-buffer / 延迟光照 / 融合间接 / 融合合成等三缓冲
// 阶段纹理此刻持有目标帧内容（TAA/ToneMapping 输出为模块自有持久纹理——
// R27 起同样可保真回读，加入 dump 面；此前"RG 瞬态无法回读"的前提只对
// 真·RG 瞬态成立）。读回走与 harness 捕获同一已验证通道
//（独立命令缓冲 barrier→CopyTextureToBuffer→Submit→WaitForCompletion→Map），
// 逐张算采样网格 mean/max，一行一阶段写 stderr：首个 mean=0 的阶段即黑帧
// 的"无写入"分界。诊断专用：不参与渲染，不改变任何管线行为。
// ============================================================================
namespace {
/// RGBA16F 半精度解码（与 FusionCompositeModule IND_STATS 同款实现）。
float R23F16Decode(u16 h16) {
    const u32 sign = (h16 >> 15) & 1u, exp = (h16 >> 10) & 0x1Fu, mant = h16 & 0x3FFu;
    if (exp == 0u) return 0.0f;
    const u32 bits = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// R64：RGBA16F 半精度编码（copy-write 判别器的 pattern 上传用）。
/// 正常范围截断实现（判别 pattern 取 2 的幂/精确可表示值，无舍入路径）。
u16 R23F16Encode(float f) {
    u32 bits = 0;
    std::memcpy(&bits, &f, 4);
    const u32 sign = (bits >> 16) & 0x8000u;
    const s32 exp = static_cast<s32>((bits >> 23) & 0xFFu) - 127 + 15;
    const u32 mant = (bits >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<u16>(sign);             // 下溢 → ±0
    if (exp >= 31) return static_cast<u16>(sign | 0x7C00u);  // 上溢 → ±inf
    return static_cast<u16>(sign | (static_cast<u32>(exp) << 10) | mant);
}

void R23BlackStageDumpTexture(rhi::RHIDeviceBase* device, const char* name,
                              rhi::ResourceHandle tex) {
    using namespace rhi;
    if (!device) return;
    if (tex == handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_BLACK_STAGE] " << name << " tex=INVALID" << std::endl;
        return;
    }
    const DataFormat fmt = device->GetTextureFormat(tex);
    u32 w = 0, h = 0;
    if (!device->GetTextureSize(tex, w, h) || w == 0 || h == 0) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_BLACK_STAGE] " << name << " size unavailable" << std::endl;
        return;
    }
    u32 bytesPerPixel = 0, channels = 0;
    if (fmt == DataFormat::RGBA16_Float) { bytesPerPixel = 8; channels = 4; }
    else if (fmt == DataFormat::RGBA8_UNorm || fmt == DataFormat::BGRA8_UNorm) { bytesPerPixel = 4; channels = 4; }
    // R25：D32（r24b dump 面上 fmt=78 被 skip——deferred frag 的 depth>=1
    // 天空分支判定直接消费该纹理，是 deferred_out 黑帧定位的关键缺口）与
    // R8（ShadowFilter 半分辨率可见性，shadowVisibility=Lo 的乘法因子）补
    // 进 dump 面。D32 单平面无模板，footprint 按位布局=R32F 同式解码。
    else if (fmt == DataFormat::R32_Float || fmt == DataFormat::D32_Float) { bytesPerPixel = 4; channels = 1; }
    else if (fmt == DataFormat::R8_UNorm) { bytesPerPixel = 1; channels = 1; }
    if (bytesPerPixel == 0) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_BLACK_STAGE] " << name << " " << w << "x" << h
            << " fmt=" << static_cast<unsigned>(fmt) << " unsupported (skipped)" << std::endl;
        return;
    }

    BufferDesc bd{};
    bd.size = static_cast<u64>(w) * h * bytesPerPixel;
    bd.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
    bd.memoryUsage = GPUMemoryUsage::Readback;
    ResourceHandle stage = device->CreateBuffer(bd);
    if (stage == handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_BLACK_STAGE] " << name << " staging buffer creation failed" << std::endl;
        return;
    }
    bool ok = false;
    CommandBufferHandle ch = device->CreateCommandBuffer(CommandQueueType::Graphics);
    if (ch != handles::INVALID_COMMAND_BUFFER) {
        if (RHICommandBuffer* c = GetCommandBuffer(ch)) {
            if (c->Begin()) {
                // beforeState=Unknown：tracker 权威解析当前态（D3D12CommandBuffer
                // R21-A 语义），避免对阶段纹理实际遗留态做错误假设。
                ResourceBarrier toCopy{};
                toCopy.resource = tex;
                toCopy.beforeState = ResourceState::Unknown;
                toCopy.afterState = ResourceState::CopySource;
                toCopy.subresource = RHI_ALL_SUBRESOURCES;
                toCopy.queueFamily = 0xFFFFFFFF;
                c->InsertBarrier(&toCopy, 1);
                BufferTextureCopyRegion rr{};
                rr.imageSubresource.mipLevel = 0;
                rr.imageSubresource.baseArrayLayer = 0;
                rr.imageSubresource.layerCount = 1;
                rr.imageExtent = {w, h, 1};
                c->CopyTextureToBuffer(tex, stage, &rr, 1);
                c->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                                  AccessFlag::TransferWrite, AccessFlag::HostRead);
                ResourceBarrier back{};
                back.resource = tex;
                back.beforeState = ResourceState::CopySource;
                back.afterState = ResourceState::ShaderResource;
                back.subresource = RHI_ALL_SUBRESOURCES;
                back.queueFamily = 0xFFFFFFFF;
                c->InsertBarrier(&back, 1);
                ok = c->End() && c->Submit() && c->WaitForCompletion();
            }
        }
        device->DestroyCommandBuffer(ch);
    }
    if (ok) {
        if (const u8* p = static_cast<const u8*>(device->MapBuffer(stage, 0, bd.size))) {
            // 采样网格 ≤64×64：黑/非黑的判别不需要全像素统计。
            const u32 stepX = w / 64u ? w / 64u : 1u;
            const u32 stepY = h / 64u ? h / 64u : 1u;
            double sum[4] = {0.0, 0.0, 0.0, 0.0};
            float maxLum = 0.0f;
            u64 n = 0;
            for (u32 y = 0; y < h; y += stepY) {
                for (u32 x = 0; x < w; x += stepX) {
                    const u8* t = p + (static_cast<size_t>(y) * w + x) * bytesPerPixel;
                    float c[4] = {0.f, 0.f, 0.f, 0.f};
                    if (fmt == DataFormat::RGBA16_Float) {
                        for (u32 k = 0; k < 4; ++k)
                            c[k] = R23F16Decode(reinterpret_cast<const u16*>(t)[k]);
                    } else if (fmt == DataFormat::R32_Float || fmt == DataFormat::D32_Float) {
                        float f;
                        std::memcpy(&f, t, 4);
                        c[0] = f;
                    } else {
                        for (u32 k = 0; k < 4; ++k) c[k] = t[k] / 255.0f;
                    }
                    const float lum = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
                    if (lum == lum) {  // NaN 跳过（与 IND_STATS 同口径）
                        for (u32 k = 0; k < channels; ++k) sum[k] += c[k];
                        if (lum > maxLum) maxLum = lum;
                        ++n;
                    }
                }
            }
            if (n > 0) {
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[D3D12_BLACK_STAGE] " << name << " " << w << "x" << h
                    << " fmt=" << static_cast<unsigned>(fmt)
                    << " rgb=(" << (sum[0] / n) << "," << (sum[1] / n) << "," << (sum[2] / n) << ")"
                    << " meanLum=" << ((0.2126 * sum[0] + 0.7152 * sum[1] + 0.0722 * sum[2]) / n)
                    << " maxLum=" << maxLum << std::endl;
            } else {
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[D3D12_BLACK_STAGE] " << name << " all sampled texels NaN" << std::endl;
            }
            device->UnmapBuffer(stage);
        } else {
            ok = false;
        }
    }
    if (!ok) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_BLACK_STAGE] " << name << " readback failed" << std::endl;
    }
    device->DestroyBuffer(stage);
}

/// R32：GPU structured buffer 内容统计探针（DDGI irradiance 等——MapBuffer
/// 读不到 DEFAULT+UA buffer 的 GPU 内容，走 CopyBuffer→READBACK 同款通道），
/// 输出前 sampleBytes 字节的 float mean/max/非零计数。诊断专用，同 env 门控。
void R23BlackStageDumpBufferStats(rhi::RHIDeviceBase* device, const char* name,
                                  rhi::ResourceHandle buf, u64 sampleBytes) {
    using namespace rhi;
    if (!device) return;
    if (buf == handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_BLACK_STAGE] " << name << " buf=INVALID" << std::endl;
        return;
    }
    if (sampleBytes == 0 || sampleBytes > (1u << 20)) sampleBytes = 1024;
    BufferDesc bd{};
    bd.size = sampleBytes;
    bd.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
    bd.memoryUsage = GPUMemoryUsage::Readback;
    ResourceHandle stage = device->CreateBuffer(bd);
    if (stage == handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_BLACK_STAGE] " << name << " staging buffer creation failed" << std::endl;
        return;
    }
    bool ok = false;
    CommandBufferHandle ch = device->CreateCommandBuffer(CommandQueueType::Graphics);
    if (ch != handles::INVALID_COMMAND_BUFFER) {
        if (RHICommandBuffer* c = GetCommandBuffer(ch)) {
            if (c->Begin()) {
                ResourceBarrier toCopy{};
                toCopy.resource = buf;
                toCopy.resourceType = ResourceType::Buffer;
                toCopy.beforeState = ResourceState::Unknown;
                toCopy.afterState = ResourceState::CopySource;
                toCopy.subresource = RHI_ALL_SUBRESOURCES;
                toCopy.queueFamily = 0xFFFFFFFF;
                c->InsertBarrier(&toCopy, 1);
                c->CopyBuffer(buf, stage, 0, 0, sampleBytes);
                c->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                                  AccessFlag::TransferWrite, AccessFlag::HostRead);
                ok = c->End() && c->Submit() && c->WaitForCompletion();
            }
        }
        device->DestroyCommandBuffer(ch);
    }
    if (ok) {
        if (const float* p = static_cast<const float*>(device->MapBuffer(stage, 0, sampleBytes))) {
            const u64 n = sampleBytes / sizeof(float);
            double sum = 0.0;
            float mx = 0.0f, mn = 0.0f;
            u64 finite = 0;
            for (u64 i = 0; i < n; ++i) {
                const float f = p[i];
                if (f != f) continue;  // NaN 跳过
                sum += f;
                if (i == 0) { mx = mn = f; }
                if (f > mx) mx = f;
                if (f < mn) mn = f;
                ++finite;
            }
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[D3D12_BLACK_STAGE] " << name << " bufStats floats=" << n
                << " finite=" << finite
                << " mean=" << (finite ? sum / finite : 0.0)
                << " min=" << mn << " max=" << mx << std::endl;
            device->UnmapBuffer(stage);
        } else {
            ok = false;
        }
    }
    if (!ok) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_BLACK_STAGE] " << name << " buffer readback failed" << std::endl;
    }
    device->DestroyBuffer(stage);
}

/// R35：最小 UAV 写探针——自建 64×64 RGBA16F 纹理 + 单 binding StorageImage
/// 管线 + set，imageStore 常数色后经既有 dump 通道读回。与业务 pass 零耦合
///（业务绑定/根签名/RG 状态全不经过）：读回非零 = 引擎 UAV 写路径活
///（死写为 pass 级问题）；读回零 = 引擎级 UAV 写失效（描述符物化/根签名/
/// 状态机方向收敛）。taskM §12-13：四管线（voxelization/ShadowBlit/SPGI/
/// DDGI）同形态"dispatch 录制有效 → imageStore 落零"且 RT 写全活。
void R34UavWriteProbe(rhi::RHIDeviceBase* device, rhi::ResourceHandle srcTex,
                      rhi::ResourceHandle depthTex,
                      rhi::ResourceHandle outOverride = rhi::handles::INVALID_RESOURCE,
                      const char* label = "uav_probe") {
    using namespace rhi;
    // —— 资源（任一创建失败即退出，fail 声明进日志） ——
    // R43：outOverride 非空时把常数写进调用方指定的纹理（如 blit 的
    // shadowMap）——区分"shadowMap 本体可写性/其 UAV 持久槽内容正确性"
    // 与"blit 管线/set 自身问题"：探针管线写 shadowMap 落地 = shadowMap
    // 与 UAV 通路全活，blit 死因收窄到 blit 的 set/管线/输入。
    TextureDesc td{};
    td.size = {64, 64, 1};
    td.format = DataFormat::RGBA16_Float;
    td.type = TextureType::Texture2D;
    td.usage = TextureUsage::UnorderedAccess | TextureUsage::ShaderResource |
               TextureUsage::CopySource;
    td.memoryUsage = GPUMemoryUsage::Static;
    ResourceHandle tex = outOverride != handles::INVALID_RESOURCE
                             ? outOverride
                             : device->CreateTexture(td);

    DescriptorSetLayoutBinding b[3]{};
    b[0].binding = 0;
    b[0].descriptorCount = 1;
    b[0].descriptorType = DescriptorType::StorageImage;
    b[0].stageFlags = ShaderStage::Compute;
    b[1].binding = 1;
    b[1].descriptorCount = 1;
    b[1].descriptorType = DescriptorType::SampledImage;
    b[1].stageFlags = ShaderStage::Compute;
    b[2].binding = 2;
    b[2].descriptorCount = 1;
    b[2].descriptorType = DescriptorType::SampledImage;
    b[2].stageFlags = ShaderStage::Compute;
    DescriptorSetLayoutDesc layoutDesc{3, b};
    auto setLayout = device->CreateDescriptorSetLayout(layoutDesc);
    PipelineLayoutDesc pipeLayoutDesc{1, &setLayout};
    auto pipeLayout = device->CreatePipelineLayout(pipeLayoutDesc);
    auto descSet = device->CreateDescriptorSet({setLayout});

    const std::string relPath =
        utils::ShaderRegistry::ResolveShaderPath(
            RHIPlatform::D3D12, "Engine/Graphics/Vulkan/shaders/Debug/UavProbe.comp.spv");
    std::ifstream file(relPath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_UAV_PROBE] shader open failed: " << relPath << std::endl;
        return;
    }
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<u8> code(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char*>(code.data()), size)) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_UAV_PROBE] shader read failed: " << relPath << std::endl;
        return;
    }
    auto shader = device->CreateShader(code.data(), code.size(),
                                       ShaderStage::Compute, "main");

    if (tex == handles::INVALID_RESOURCE || setLayout == handles::INVALID_RESOURCE ||
        pipeLayout == handles::INVALID_PIPELINE_LAYOUT ||
        descSet == handles::INVALID_RESOURCE || shader == handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_UAV_PROBE] resource creation failed tex=" << tex
            << " layout=" << setLayout << " pipeLayout=" << pipeLayout
            << " set=" << descSet << " shader=" << shader << std::endl;
        return;
    }

    ComputePipelineDesc pd{};
    pd.layout = pipeLayout;
    pd.computeShader = shader;
    pd.threadGroupSize = {8, 8, 1};
    auto pipe = device->CreateComputePipeline(pd);
    if (pipe == handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render")
            << "[D3D12_UAV_PROBE] pipeline creation failed" << std::endl;
        return;
    }

    // R40：双绑定——b0 探针输出（StorageImage），b1 = gbuffer albedo 源
    //（SampledImage）——shader 输出 = 常数 + 采样值×0.5：
    //   输出 > 常数 → SRV 读活（读路径正常，死写在别处）
    //   输出 = 纯常数 → SRV 读零（描述符/状态错位实锤）
    //   输出 = 零 → UAV 写死（不应出现——R35b 已证独立 cmd 写活）
    DescData params[3]{
        {0, DescriptorType::StorageImage, tex},
        {1, DescriptorType::SampledImage, srcTex},
        {2, DescriptorType::SampledImage, depthTex},
    };
    UpdateDesc(device, descSet, params, 3);

    // —— dispatch（独立命令缓冲，与 dump 读回同一提交纪律） ——
    bool dispatched = false;
    CommandBufferHandle ch = device->CreateCommandBuffer(CommandQueueType::Graphics);
    if (ch != handles::INVALID_COMMAND_BUFFER) {
        if (RHICommandBuffer* c = GetCommandBuffer(ch)) {
            if (c->Begin()) {
                ResourceBarrier toUav{};
                toUav.resource = tex;
                toUav.beforeState = ResourceState::Unknown;
                toUav.afterState = ResourceState::UnorderedAccess;
                toUav.subresource = RHI_ALL_SUBRESOURCES;
                toUav.queueFamily = 0xFFFFFFFF;
                c->InsertBarrier(&toUav, 1);
                c->BindComputePipeline(pipe);
                c->BindDescriptorSets(PipelineBindPoint::Compute, pipeLayout,
                                      0, 1, &descSet, 0, nullptr);
                c->Dispatch(8, 8, 1);
                dispatched = c->End() && c->Submit() && c->WaitForCompletion();
            }
        }
        device->DestroyCommandBuffer(ch);
    }
    PRIMAL_LOG_STREAM(Error, "Render")
        << "[D3D12_UAV_PROBE] label=" << (label ? label : "uav_probe")
        << " dispatch " << (dispatched ? "submitted" : "FAILED")
        << " — readback follows" << std::endl;

    // —— 读回（既有 dump 通道；tracker 权威解析 UA→CopySource） ——
    R23BlackStageDumpTexture(device, label ? label : "uav_probe", tex);

    // —— 清理（override 目标属调用方，不销毁） ——
    if (outOverride == handles::INVALID_RESOURCE) device->DestroyTexture(tex);
    device->DestroyDescriptorSet(descSet);
    device->DestroyPipeline(pipe);
    device->DestroyPipelineLayout(pipeLayout);
    device->DestroyShader(shader);
    device->DestroyDescriptorSetLayout(setLayout);
}
} // namespace


// RenderWithCommandBuffer (uses caller's pre-allocated CB — matches working pattern)
// ============================================================================


// ============================================================================
// T8.13 P0: GPU per-pass profiler (RG_PROF=1). The RenderGraph already records
// per-pass GPU timestamps (RenderPass desc bracketing for graphics passes,
// WriteTimestamp for compute) and resolves them at the next Execute entry;
// this only aggregates passExecutionTimes_ over a window and prints the
// Top-N by average GPU ms.
// ============================================================================
// The sequence identifies the graph's timestamp recording/resolution, not display.
static void AuditGraphTiming(RenderGraph& graph, u64 frame, const char* entry) {
    if (!cpu_stall_audit::Timing() || !cpu_stall_audit::state.active) return;
    cpu_stall_audit::Scope phase("render.report_graph_timing");
    const bool fresh = graph.HasFreshTimestampResults();
    std::ostringstream out;
    out << "[CPU_STALL_RG] {\"frame\":" << frame
        << ",\"graph\":" << cpu_stall_audit::state.graph << ",\"entry\":" << std::quoted(entry)
        << ",\"recording_sequence\":" << graph.GetTimestampRecordingSequence()
        << ",\"resolved_sequence\":" << graph.GetTimestampResolvedSequence()
        << ",\"fresh\":" << fresh << ",\"query_read_ok\":" << graph.WasTimestampQueryReadSuccessful()
        << ",\"read_min\":" << graph.GetTimestampReadMin() << ",\"read_max\":" << graph.GetTimestampReadMax()
        << ",\"previous_bound\":" << graph.GetTimestampPreviousBound()
        << ",\"query_read_cpu_ms\":" << graph.GetTimestampQueryReadCpuMs();
    if (fresh) {
        out << ",\"timestamp_period_ns\":" << std::setprecision(12) << graph.GetDevice().GetTimestampPeriod()
            << ",\"pass_ms\":{";
        const char* separator = "";
        for (const auto& [name, ms] : graph.GetPassExecutionTimes()) {
            out << separator << std::quoted(name) << ':' << ms;
            separator = ",";
        }
        out << "},\"no_dispatch\":[";
        separator = "";
        for (const auto& name : graph.GetPassesWithoutDispatch()) {
            out << separator << std::quoted(name);
            separator = ",";
        }
        out << ']';
    }
    out << '}';
    prism::diag::Emit(prism::diag::kLevelInfo, "Render", out.str().c_str());
}

static void ReportGraphPassTimes(RenderGraph& graph) {
    static const bool enabled = [] {
        const char* value = std::getenv("RG_PROF");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (!enabled) return;

    static std::unordered_map<std::string, double> sumMs;
    static std::unordered_map<std::string, u32> cnt;
    // Pass sums are diagnostic only. Concurrent intervals can overlap.
    static std::unordered_map<std::string, std::vector<double>> valsMs;
    static std::vector<double> frameTotals;
    static u32 frames = 0;

    static u32 missing = 0;
    static u32 samples = 0;
    const auto& timings = graph.GetPassExecutionTimes();
    if (graph.HasFreshTimestampResults() && graph.WasTimestampQueryReadSuccessful() && !timings.empty()) {
        double thisFrameTotal = 0.0;
        for (const auto& [name, ms] : timings) {
            sumMs[name] += ms;
            cnt[name] += 1;
            valsMs[name].push_back(ms);
            thisFrameTotal += ms;
        }
        frameTotals.push_back(thisFrameTotal);
        ++samples;
    } else {
        ++missing;
    }
    if (++frames < 120) return;
    PRIMAL_LOG_STREAM(Error, "Render") << "[RG-Perf] valid=" << samples << " missing=" << missing
                                       << " observations=" << frames << std::endl;
    if (!samples) {
        frames = missing = 0;
        return;
    }

    auto percentile = [](std::vector<double> v, double p) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        const size_t idx = static_cast<size_t>(std::ceil(p * v.size())) - 1;
        return v[idx];
    };

    const double totalP50 = percentile(frameTotals, 0.50);
    const double totalP95 = percentile(frameTotals, 0.95);
    double totalMean = 0.0;
    for (double t : frameTotals) totalMean += t;
    totalMean /= frameTotals.size();

    std::vector<std::pair<std::string, double>> rows;
    double total = 0.0;
    for (const auto& [n, s] : sumMs) {
        rows.push_back({n, s / cnt.at(n)});
        total += s / samples;
    }
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    PRIMAL_LOG_STREAM(Error, "Render") << "[RG-Perf] === GPU pass ms over " << samples << " valid samples ===" << std::endl;
    PRIMAL_LOG_STREAM(Error, "Render") << "[RG-Perf] PASS_SUM p50=" << totalP50
                                       << " p95=" << totalP95
                                       << " mean=" << totalMean << " ms" << std::endl;
    u32 shown = 0;
    for (const auto& [n, avg] : rows) {
        if (shown++ >= 24) break;
        const double p95 = percentile(valsMs[n], 0.95);
        PRIMAL_LOG_STREAM(Error, "Render") << "  " << avg << "  p95=" << p95 << "  " << n
                                          << " samples=" << cnt.at(n) << std::endl;
    }
    PRIMAL_LOG_STREAM(Error, "Render") << "[RG-Perf] TOTAL(sum of passes) = " << total << " ms/frame" << std::endl;

    sumMs.clear();
    cnt.clear();
    valsMs.clear();
    frameTotals.clear();
    frames = missing = samples = 0;
}

// Same platform gate as LumenDDGIPass::VarianceFenceEnabled: the ticket
// machinery is backend-neutral (FrameSlotCompletion + frame fence + WaitForSync),
// so D3D12 can authenticate its variance readback exactly like Vulkan. Keeping
// this Vulkan-only left the D3D12 scheduler on an unproven N-2 copy.
static bool VarianceFenceRequested(const rhi::RHIDeviceBase* device) {
    if (!device) return false;
    const auto platform = device->GetPlatform();
    return (platform == rhi::RHIPlatform::Vulkan ||
            platform == rhi::RHIPlatform::D3D12) &&
        lumen::GetVarianceReadbackMode() != lumen::VarianceReadbackMode::Legacy;
}
u64 StandardRenderPipeline::BeginVarianceFenceFrame(u32 slot,rhi::CommandBufferHandle command,rhi::SyncHandle fence,u64 nativeFrame) {
    if(!VarianceFenceRequested(device_) || variance_submission_ticket_>=~u64(0)-1)return 0;
    const u64 ticket=++variance_submission_ticket_;
    const auto witness=surface_cache_pass_?surface_cache_pass_->GetGeometryWitnessView(slot):lumen::SurfaceCachePass::GeometryWitnessView{};
    for(auto& volume:ddgi_volumes_)if(volume){volume->SetVarianceFenceSceneProvider(surface_cache_pass_.get());volume->SyncVarianceFenceScene(witness.scene_epoch,witness.source_digest);volume->BeginVarianceFenceFrame(slot,command,fence,nativeFrame,ticket);}
    return ticket;
}
void StandardRenderPipeline::CommitVarianceFenceFrame(u32 slot,rhi::CommandBufferHandle command,rhi::SyncHandle fence,u64 nativeFrame,u64 ticket,bool success) {
    if(!VarianceFenceRequested(device_))return;
    for(auto& volume:ddgi_volumes_)if(volume)volume->CommitVarianceFenceFrame(slot,command,fence,nativeFrame,ticket,success);
}

// In an idle, unchanged world the graphics queue still owns the previous
// frame's images. Save the CPU cursors which encoding advances, not the images.
// This object never outlives the synchronous call or crosses a world boundary.
struct StandardRenderPipeline::EditorRecording::History {
    StandardRenderPipeline& p;
    RHICommandBuffer& command;
    u64 frame = p.frameCount_, lighting = p.lighting_revision_;
    std::array<u64, 4> geometry = p.scene_snapshot_->GetDepthIdentity();
    m4x4 view = p.view_matrix_, projection = p.proj_matrix_;
    m4x4 previousView = p.prev_view_matrix_, previousProjection = p.prev_proj_matrix_;
    m4x4 taaVP = p.prev_taa_view_proj_, environmentVP = p.environment_visibility_prev_view_projection_;
    v3 position = p.camera_position_;
    RenderView::CameraSource source = p.camera_source_;
    u32 environmentFrame = p.environment_visibility_vp_frame_;
    bool cameraCut = p.camera_cut_this_frame_, hasTaa = p.has_prev_taa_view_proj_;
    GIAdaptiveGovernor governor = p.gi_governor_;
    nanite::GPUDrivenDrawPipeline::FrameHistory draw = nanite::GPUDrivenDrawPipeline::Get().CaptureFrameHistory();
    nanite::DepthHistoryManager::FrameHistory depth = p.depth_history_->CaptureFrameHistory();
    PostProcess::TAAHistory taa = PostProcess::CaptureTAAHistory();
    PostProcess::SSRHistory ssr = PostProcess::CaptureSSRHistory();
    PostProcess::ToneMappingHistory tone = PostProcess::CaptureToneMappingHistory();
    lumen::SurfaceCachePass::FrameHistory surface = p.surface_cache_pass_->CaptureFrameHistory();
    std::array<lumen::LumenDDGIPass::FrameHistory, 4> volumes;
    u32 count = p.ddgi_volume_count_;

    History(StandardRenderPipeline& pipeline, RHICommandBuffer& cmd) : p(pipeline), command(cmd) {}
};

StandardRenderPipeline::EditorRecording::~EditorRecording() = default;

StandardRenderPipeline::EditorRecording::EditorRecording(StandardRenderPipeline& p, RHICommandBuffer& command) {
    // A strict capture can reject a missing view after recording. Keep the
    // checkpoint off the continuous viewport path unless explicitly requested.
    const char* resume = std::getenv("PRIMAL_EDITOR_RESUME_RECORDING");
    const bool enabled = resume ? std::strcmp(resume, "1") == 0 : p.strict_debug_capture_;
    if (!enabled) return;
    // This path does not own borrowed commands, in-flight readers, streaming
    // changes or the independent temporal cursors of the optional GI passes.
    if (!p.editor_world_lights_ || !p.world_lights_enabled_ || p.editor_mode_ ||
        p.track_resource_submissions_ || p.uncertain_submission_ || p.viewport_size_changed_ ||
        p.settings_dirty_ || p.gi_history_dirty_ || !p.prev_matrices_valid_ ||
        p.screen_probe_pass_ || p.wrc_volume_count_ || p.froxel_fog_pass_ || p.refl_specular_pass_ ||
        p.world_bounce_reference_.ReusesStaticInputs() || !p.sc_registration_done_ ||
        nanite::GPUDrivenDrawPipeline::Get().HasMergedSkinning() ||
        !p.surface_cache_pass_ || !p.depth_history_ || !p.ddgi_volume_count_ ||
        !p.current_scene_ || p.current_scene_->SceneIdentity() != p.last_bound_scene_id_ ||
        !p.scene_snapshot_ || p.scene_snapshot_->HasPendingGeometry() ||
        p.scene_snapshot_->NeedsFullRebuild(*p.current_scene_, p.current_scene_->GeometryRevision())) return;

    const auto platform = p.device_->GetPlatform();
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    if (platform == RHIPlatform::Vulkan)
        static_cast<VulkanCommandBuffer&>(command).BeginEditorLayoutRecording();
    else
#endif
    if (platform != RHIPlatform::Metal) return;

    auto h = std::make_unique<History>(p, command);
    if (!h->surface.owner) return;
    for (u32 i = 0; i < h->count; ++i) {
        if (!p.ddgi_volumes_[i]) return;
        h->volumes[i] = p.ddgi_volumes_[i]->CaptureFrameHistory();
        if (!h->volumes[i].owner) return;
    }
    history_ = std::move(h);
}

bool StandardRenderPipeline::EditorRecording::MissingRequestedView() const {
    return history_ && history_->p.strict_debug_capture_ && !history_->p.WasDebugViewDrawn();
}

bool StandardRenderPipeline::EditorRecording::TryCancel() {
    auto h = std::move(history_);
    if (!h) return false;
    auto& p = h->p;
    if (!p.CanRecordFrame() || !p.recorded_temporal_ || !p.recorded_surface_cache_ ||
        p.recorded_nanite_draw_ != &h->command || p.frameCount_ != h->frame + 1 ||
        p.ddgi_volume_count_ != h->count || p.lighting_revision_ != h->lighting ||
        nanite::GPUDrivenDrawPipeline::Get().HasMergedSkinning() ||
        p.scene_snapshot_->GetDepthIdentity() != h->geometry ||
        p.current_scene_->GeometryRevision() != h->geometry[1]) return false;

    // End on Metal closes the encoders even if encoding failed. Vulkan
    // additionally needs a complete layout journal and a successful End.
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    if (p.device_->GetPlatform() == RHIPlatform::Vulkan) {
        if (!static_cast<VulkanCommandBuffer&>(h->command).CancelEditorLayoutRecording()) return false;
    } else
#endif
    if (h->command.GetState() != CommandBufferState::RecordingEnded &&
        h->command.GetState() != CommandBufferState::Recording) return false;

    // If any resource was replaced during recording the caller must discard
    // and rebuild as usual. No restored metadata is published in that case.
    if (!PostProcess::RestoreTAAHistory(h->taa) || !PostProcess::RestoreSSRHistory(h->ssr) ||
        !PostProcess::RestoreToneMappingHistory(h->tone)) return false;
    for (u32 i = 0; i < h->count; ++i)
        if (!p.ddgi_volumes_[i] || !p.ddgi_volumes_[i]->RestoreFrameHistory(std::move(h->volumes[i])))
            return false;
    if (!p.surface_cache_pass_->RestoreFrameHistory(std::move(h->surface))) return false;

    p.DiscardCurrentRecording(static_cast<u32>(h->frame % 3), true);
    nanite::GPUDrivenDrawPipeline::Get().RestoreFrameHistory(h->draw);
    p.depth_history_->RestoreFrameHistory(h->depth);
    if (p.recorded_voxelization_) nanite::GlobalSDF::Get().MarkAllCascadesForRevox();
    p.gi_governor_ = h->governor;
    p.view_matrix_ = h->view;
    p.proj_matrix_ = h->projection;
    p.prev_view_matrix_ = h->previousView;
    p.prev_proj_matrix_ = h->previousProjection;
    p.camera_position_ = h->position;
    p.camera_source_ = h->source;
    p.prev_taa_view_proj_ = h->taaVP;
    p.has_prev_taa_view_proj_ = h->hasTaa;
    p.camera_cut_this_frame_ = h->cameraCut;
    p.environment_visibility_prev_view_projection_ = h->environmentVP;
    p.environment_visibility_vp_frame_ = h->environmentFrame;
    p.frameCount_ = h->frame;
    return true;
}

void StandardRenderPipeline::RenderWithCommandBuffer(
    RenderScene& scene, RenderView& view,
    ResourceHandle target, const TextureDesc& targetDesc,
    RHICommandBuffer* cmd, u32 bufferIndex,
    CommandBufferHandle cmdHandle,
    SyncHandle signalFence, bool allowBatchRetry)
{
    cpu_stall_audit::Scope cpuRender("render.with_command_buffer");
    recorded_voxelization_ = false;
    geometry_frame_deferred_ = false;
    retry_reason_ = RetryReason::None;
    debug_view_drawn_ = false;
    indirect_drawn_ = false;
    sc_pass_available_this_frame_ = false;
    if (!CanRecordFrame() || !RecoverPendingSubmission() || !PrepareViewportResources()) return;
    lumen::LightDispatchRecording lightRecording{};
    if (borrowed_light_slots_) {
        if (!device_ || !cmd || !cmd->CanRecord() || cmd->GetType() != CommandQueueType::Graphics ||
            cmdHandle == handles::INVALID_COMMAND_BUFFER || cmd != rhi::GetCommandBuffer(cmdHandle) ||
            signalFence == handles::INVALID_SYNC || borrowed_slot_ != UINT32_MAX || light_slots_.Pending() ||
            bufferIndex != lumen::DDGISlotsForFrame(static_cast<u32>(frameCount_)).writeIndex ||
            !device_->FrameSlotCompletions().CanReuse(bufferIndex, 0)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[SurfaceCache] borrowed frame did not acquire its write slot";
            return;
        }
        lightRecording = {cmdHandle, signalFence, device_->FrameSlotCompletions().Serial(bufferIndex)};
    }
    PollResourceSubmissions(bufferIndex);
    p0rg::Scope observeGraph(renderGraph_.get(), "rwcb", frameCount_, bufferIndex,
                             render_width_, render_height_, targetDesc.size.x, targetDesc.size.y,
                             viewport_size_changed_, settings_.quality.enable_ssao && !screen_space_ao_suspended_);
    CaptureWorldLights(scene);
    if(VarianceFenceRequested(device_)) {
        const auto varianceCommand=(cmd && cmd==rhi::GetCommandBuffer(cmdHandle) && cmd->GetType()==rhi::CommandQueueType::Graphics)
            ?cmdHandle:rhi::handles::INVALID_COMMAND_BUFFER;
        for(auto& volume:ddgi_volumes_)if(volume)volume->ValidateVarianceFenceCommand(bufferIndex,varianceCommand);
    }
    if(environment_visibility_module_)environment_visibility_module_->ResetPairReceipt();
    if (gi_gather_module_) { gi_gather_module_->ResetCrossRayPairReceipt(); gi_gather_module_->ResetInstancePayloadReceipt(); gi_gather_module_->ResetEqualBoxReceipt(); gi_gather_module_->ResetGeometryCompactTraversalUsed(); gi_gather_module_->ResetGeometryUpperBVHUsed(); gi_gather_module_->ResetGeometryQueryKernelUsed(); gi_gather_module_->ResetGeometryBoundsFirstUsed(); }
    // Phase 5b: 本 twin 路径的 RG 在函数内多次 Clear/重建，规范身份的导入
    // 时机与图生命周期耦合——保持下方消费点的 IsValid() 回退（= 旧 per-site
    // 导入），待本路径图生命周期梳理后再接入 producer identity。
    RGResourceHandle gbufferDepthRG{}, gbufferAlbedoRG{}, gbufferNormalRG{}, gbufferOrmRG{};
    // A13/T0.11: on a viewport size change, drop all screen-space history
    // before this frame records — TAA re-inits from the current frame instead
    // of blending a different-size history (black/mixed-frame regression),
    // SPGI drops its probe temporal accumulator.
    if (viewport_size_changed_) {
        viewport_size_changed_ = false;
        PostProcess::ResetTAAHistory();
        ResetScreenSpaceGIHistory();
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[Pipeline] Viewport resized to " << render_width_ << "x" << render_height_
            << " — screen-space history reset." << std::endl;
    }

    // A deferred Player attempt must not consume another GI scheduling tick.
    const bool deferBudgets = allowBatchRetry && product_world_gi_ && world_lights_enabled_ &&
                              nanite::GPUDrivenDrawPipeline::Get().IsBatchingEnabled();
    if (!deferBudgets) AdvanceGIBudgets();

    if (product_world_gi_ && model_lods_.empty()) SyncEntitiesToRenderScene(scene);
    if (!world_lights_enabled_) RefreshLightingHistory();
    {
        cpu_stall_audit::Scope phase("render.scene_change");
        if (!OnSceneChanged(scene, current_scene_ == nullptr)) {
            geometry_frame_deferred_ = true;
            return;
        }
    }
    current_scene_ = &scene;
    frame_view_ = &view;  // consumed by the optional GeometryDebug overlay
    auto startTime = std::chrono::high_resolution_clock::now();
    if (!device_ || !cmd || !renderGraph_) return;

    if (settings_dirty_ && !ApplyConfigChanges()) return;

    u32 cbIdx = bufferIndex;
    // Render-space coordinates. The last two cover bright regions of the frozen
    // GI-off image (sky and a sunlit surface); the first three also sample shade.
    // Points 5-7 (2026-11-25) land on the two regions where the mode-0
    // D3D12/Vulkan pair shows visible indirect-light differences: the right
    // banners (screen x~1152-1216, y~384-576) and the upper-left arch
    // (screen 512,160). They let [F350GIPixel] attribute the difference to
    // DDGI vs SPGI at the hotspot instead of inferring it from a global PSNR.
    static constexpr u32 deferredPixels[][2] = {
        {300, 40}, {1520, 1310}, {1964, 594}, {1200, 10}, {2160, 900},
        {2304, 768}, {2432, 1152}, {1024, 320}, {1564, 986}, // point 8: screen (782,493)
        {2400, 760}, {1708, 872} // red and green cloth at screen (1200,380), (854,436)
    };
    constexpr u32 samplesPerMrt = std::size(deferredPixels);
    constexpr u32 samplesPerPhase = 2 * samplesPerMrt;
    static constexpr const char* giSampleNames[] = {"ddgi", "spgi", "ssgi", "indirect", "composite"};
    constexpr u32 giSampleOffset = 2 * samplesPerPhase + 3 * samplesPerMrt;
    static constexpr const char* probeSampleNames[] = {"position", "normal", "ray0_hit", "ray0_radiance", "filtered_SH0"};
    constexpr u32 probeSampleOffset = giSampleOffset + std::size(giSampleNames) * samplesPerMrt;
    constexpr u32 sampleStride = 512; // D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT
    constexpr u64 ddgiSampleOffset = sampleStride * probeSampleOffset + std::size(probeSampleNames) * samplesPerMrt * sizeof(math::v4);
    // 2026-11-25: Surface Cache lighting-atlas parity digest. DDGI Finalize and
    // SPGI TraceFinalize both sample this atlas, so an atlas difference explains
    // a matching offset in both GI paths (the vault shows ~10-12% in each).
    // LUMEN_COMPARE has no D3D12 capture bridge, so this uses the same one-shot
    // texture->readback path as the other F350 dumps and works on both backends.
    // PRIMAL_F350_SC_ATLAS=1; consumed one frame after capture (GPU completed).
    static const bool scAtlasDump = std::getenv("PRIMAL_F350_SC_ATLAS") != nullptr;
    if (scAtlasDump && frameCount_ == 351 && surface_cache_pass_ &&
        surface_cache_pass_->IsInitialized()) {
        const auto atlas = surface_cache_pass_->GetLightingAtlas(u32(frameCount_ - 1));
        u32 aw = 0, ah = 0;
        if (atlas != handles::INVALID_RESOURCE &&
            device_->GetTextureSize(atlas, aw, ah) && aw && ah) {
            // SurfaceCachePass allocates the lighting atlas as RGBA16F (8 B/texel;
            // its witness sizes[] lists texels*8 for the lighting/albedo atlases).
            const u64 bytes = u64(aw) * u64(ah) * 8ull;
            BufferDesc bd{};
            bd.size = bytes;
            bd.type = BufferType::Raw;
            bd.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
            bd.memoryUsage = GPUMemoryUsage::Readback;
            bd.name = "F350_SC_LightingAtlas";
            const auto stage = device_->CreateBuffer(bd);
            if (stage != handles::INVALID_RESOURCE) {
                const auto ch = device_->CreateCommandBuffer(CommandQueueType::Graphics);
                if (ch != handles::INVALID_COMMAND_BUFFER) {
                    if (auto* c2 = GetCommandBuffer(ch)) {
                        c2->Begin();
                        BufferTextureCopyRegion region{};
                        region.bufferOffset = 0;
                        region.imageSubresource.layerCount = 1;
                        region.imageOffset = {};
                        region.imageExtent = {aw, ah, 1u};
                        c2->CopyTextureToBuffer(atlas, stage, &region, 1);
                        c2->End();
                        c2->Submit();
                        c2->WaitForCompletion();
                        if (auto* p = static_cast<const u8*>(device_->MapBuffer(stage))) {
                            auto half = [](u16 h) {
                                u32 sign = (h & 0x8000u) << 16;
                                u32 expo = (h & 0x7C00u) >> 10;
                                u32 man = h & 0x03FFu;
                                u32 bits;
                                if (expo == 0) bits = sign;
                                else if (expo == 31) bits = sign | 0x7F800000u | (man << 13);
                                else bits = sign | ((expo - 15u + 127u) << 23) | (man << 13);
                                float f; std::memcpy(&f, &bits, 4); return f;
                            };
                            u64 digest = 1469598103934665603ull;
                            for (u64 i = 0; i < bytes; ++i) {
                                digest ^= p[i];
                                digest *= 1099511628211ull;
                            }
                            // 16x16 grid of per-tile mean luma (half-decoded, RGBA16F).
                            constexpr u32 kGrid = 16;
                            double sums[kGrid * kGrid]{};
                            u32 counts[kGrid * kGrid]{};
                            double total = 0.0;
                            for (u32 y = 0; y < ah; ++y) {
                                const u32 ty = std::min(kGrid - 1u, u32(u64(y) * kGrid / ah));
                                for (u32 x = 0; x < aw; ++x) {
                                    const u32 tx = std::min(kGrid - 1u, u32(u64(x) * kGrid / aw));
                                    const u16* t = reinterpret_cast<const u16*>(
                                        p + (u64(y) * u64(aw) + u64(x)) * 8ull);
                                    const double l = 0.2126 * half(t[0]) + 0.7152 * half(t[1]) +
                                                     0.0722 * half(t[2]);
                                    sums[ty * kGrid + tx] += l;
                                    ++counts[ty * kGrid + tx];
                                    total += l;
                                }
                            }
                            std::string cells;
                            for (u32 i = 0; i < kGrid * kGrid; ++i) {
                                char cell[20];
                                std::snprintf(cell, sizeof(cell), "%s%.3f", i ? "," : "",
                                              counts[i] ? sums[i] / counts[i] : 0.0);
                                cells += cell;
                            }
                            const double mean = (aw && ah) ? total / (double(aw) * double(ah)) : 0.0;
                            PRIMAL_LOG_STREAM(Info, "Render")
                                << "[F350SCAtlas] frame=" << frameCount_ - 1
                                << " size=" << aw << "x" << ah
                                << " bytes=" << bytes
                                << " mean_luma=" << mean
                                << " digest=0x" << std::hex << digest << std::dec
                                << " grid16=" << cells
                                << std::endl;
                            device_->UnmapBuffer(stage);
                        }
                    }
                    device_->DestroyCommandBuffer(ch);
                }
                device_->DestroyBuffer(stage);
            }
        }
    }

    // 2026-11-25: full near-volume DDGI SH readback. The SC lighting atlas was
    // ruled out (same-run digest differs only in the last bits; 236/256 tiles
    // identical to 3 dp), so the remaining question is which probes' irradiance
    // differs and by how much. 882 probes x 9 vec4 = 127 KB, one-shot copy.
    // PRIMAL_F350_DDGI_SH=1; consumed one frame after capture.
    static const bool ddgiShDump = std::getenv("PRIMAL_F350_DDGI_SH") != nullptr;
    if (ddgiShDump && frameCount_ == 351) {
        if (auto* nearVolume = GetDDGIVolume(0)) {
            const u32 slot = u32((frameCount_ - 1) % 3);
            const auto sh = nearVolume->GetIrradianceBufferBySlot(slot);
            u64 bytes = 0;
            if (sh != handles::INVALID_RESOURCE && device_->GetBufferByteSize(sh, bytes) && bytes) {
                BufferDesc bd{};
                bd.size = bytes;
                bd.type = BufferType::Raw;
                bd.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
                bd.memoryUsage = GPUMemoryUsage::Readback;
                bd.name = "F350_DDGI_NearSH";
                const auto stage = device_->CreateBuffer(bd);
                if (stage != handles::INVALID_RESOURCE) {
                    const auto ch = device_->CreateCommandBuffer(CommandQueueType::Graphics);
                    if (ch != handles::INVALID_COMMAND_BUFFER) {
                        if (auto* c2 = GetCommandBuffer(ch)) {
                            c2->Begin();
                            c2->CopyBuffer(sh, stage, 0, 0, bytes);
                            c2->End();
                            c2->Submit();
                            c2->WaitForCompletion();
                            if (auto* p = static_cast<const u8*>(device_->MapBuffer(stage))) {
                                u64 digest = 1469598103934665603ull;
                                for (u64 i = 0; i < bytes; ++i) {
                                    digest ^= p[i];
                                    digest *= 1099511628211ull;
                                }
                                constexpr u64 kProbeStride = 9ull * 16ull;  // 9 x vec4
                                const u64 probes = bytes / kProbeStride;
                                std::string luma;
                                for (u64 i = 0; i < probes; ++i) {
                                    float c[4];
                                    std::memcpy(c, p + i * kProbeStride, sizeof(c));
                                    const double l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                                    char cell[24];
                                    std::snprintf(cell, sizeof(cell), "%s%.4f", i ? "," : "", l);
                                    luma += cell;
                                }
                                PRIMAL_LOG_STREAM(Info, "Render")
                                    << "[F350DDGI_SH] frame=" << frameCount_ - 1
                                    << " slot=" << slot << " probes=" << probes
                                    << " bytes=" << bytes
                                    << " digest=0x" << std::hex << digest << std::dec
                                    << " luma0=" << luma << std::endl;
                                device_->UnmapBuffer(stage);
                            }
                        }
                        device_->DestroyCommandBuffer(ch);
                    }
                    device_->DestroyBuffer(stage);
                }
            }
        }
    }

    // 2026-11-25: per-probe mean ray distance, next to the SH dump. The full
    // near-field SH readback shows 39% of probes >5% and 27% >10% apart (max
    // 66%), so the discriminator is whether those same probes also trace
    // different distances (SDF trace / sampling) or only carry different
    // radiance (card lookup). 882 probes x 128 floats = 451 KB, one-shot copy.
    // PRIMAL_F350_DDGI_DEPTH=1; consumed one frame after capture.
    static const bool ddgiDepthDump = std::getenv("PRIMAL_F350_DDGI_DEPTH") != nullptr;
    if (ddgiDepthDump && frameCount_ == 351) {
        if (auto* nearVolume = GetDDGIVolume(0)) {
            const u32 slot = u32((frameCount_ - 1) % 3);
            const auto depthBuf = nearVolume->GetDepthBufferBySlot(slot);
            u64 bytes = 0;
            if (depthBuf != handles::INVALID_RESOURCE &&
                device_->GetBufferByteSize(depthBuf, bytes) && bytes) {
                BufferDesc bd{};
                bd.size = bytes;
                bd.type = BufferType::Raw;
                bd.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
                bd.memoryUsage = GPUMemoryUsage::Readback;
                bd.name = "F350_DDGI_NearDepth";
                const auto stage = device_->CreateBuffer(bd);
                if (stage != handles::INVALID_RESOURCE) {
                    const auto ch = device_->CreateCommandBuffer(CommandQueueType::Graphics);
                    if (ch != handles::INVALID_COMMAND_BUFFER) {
                        if (auto* c2 = GetCommandBuffer(ch)) {
                            c2->Begin();
                            c2->CopyBuffer(depthBuf, stage, 0, 0, bytes);
                            c2->End();
                            c2->Submit();
                            c2->WaitForCompletion();
                            if (auto* p = static_cast<const u8*>(device_->MapBuffer(stage))) {
                                u64 digest = 1469598103934665603ull;
                                for (u64 i = 0; i < bytes; ++i) {
                                    digest ^= p[i];
                                    digest *= 1099511628211ull;
                                }
                                constexpr u64 kFloatsPerProbe = 128ull;  // [mean64 | var64]
                                const u64 probes = bytes / (kFloatsPerProbe * sizeof(float));
                                std::string means;
                                for (u64 i = 0; i < probes; ++i) {
                                    const float* d = reinterpret_cast<const float*>(
                                        p + i * kFloatsPerProbe * sizeof(float));
                                    double sum = 0.0;
                                    for (u64 k = 0; k < 64ull; ++k) sum += d[k];
                                    char cell[24];
                                    std::snprintf(cell, sizeof(cell), "%s%.5f", i ? "," : "",
                                                  sum / 64.0);
                                    means += cell;
                                }
                                PRIMAL_LOG_STREAM(Info, "Render")
                                    << "[F350DDGI_DEPTH] frame=" << frameCount_ - 1
                                    << " slot=" << slot << " probes=" << probes
                                    << " bytes=" << bytes
                                    << " digest=0x" << std::hex << digest << std::dec
                                    << " mean=" << means << std::endl;
                                device_->UnmapBuffer(stage);
                            }
                        }
                        device_->DestroyCommandBuffer(ch);
                    }
                    device_->DestroyBuffer(stage);
                }
            }
        }
    }

    // 2026-11-25: per-probe ray radiance, after depth was ruled out (all 882
    // probes' mean hit distance agree to 0.02%). This separates "same hits,
    // different radiance" from "some rays read nothing": per-probe mean of the
    // 128 ray radiances + how many rays are exactly black, plus the first 16
    // rays of the band (probes 113-120) that drives the SH divergence.
    // PRIMAL_F350_DDGI_RAYS=1; consumed one frame after capture.
    static const bool ddgiRaysDump = std::getenv("PRIMAL_F350_DDGI_RAYS") != nullptr;
    if (ddgiRaysDump && frameCount_ == 351) {
        if (auto* nearVolume = GetDDGIVolume(0)) {
            const auto rays = nearVolume->GetRayDataBuffer();
            u64 bytes = 0;
            if (rays != handles::INVALID_RESOURCE &&
                device_->GetBufferByteSize(rays, bytes) && bytes) {
                BufferDesc bd{};
                bd.size = bytes;
                bd.type = BufferType::Raw;
                bd.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
                bd.memoryUsage = GPUMemoryUsage::Readback;
                bd.name = "F350_DDGI_Rays";
                const auto stage = device_->CreateBuffer(bd);
                if (stage != handles::INVALID_RESOURCE) {
                    const auto ch = device_->CreateCommandBuffer(CommandQueueType::Graphics);
                    if (ch != handles::INVALID_COMMAND_BUFFER) {
                        if (auto* c2 = GetCommandBuffer(ch)) {
                            c2->Begin();
                            c2->CopyBuffer(rays, stage, 0, 0, bytes);
                            c2->End();
                            c2->Submit();
                            c2->WaitForCompletion();
                            if (auto* p = static_cast<const u8*>(device_->MapBuffer(stage))) {
                                u64 digest = 1469598103934665603ull;
                                for (u64 i = 0; i < bytes; ++i) {
                                    digest ^= p[i];
                                    digest *= 1099511628211ull;
                                }
                                constexpr u64 kRayVec4 = 16ull;
                                constexpr u64 kRaysPerProbe = 128ull;
                                const u64 probes = bytes / (kRayVec4 * kRaysPerProbe);
                                std::string means, zeros;
                                for (u64 i = 0; i < probes; ++i) {
                                    double sum = 0.0;
                                    u32 black = 0;
                                    for (u64 r = 0; r < kRaysPerProbe; ++r) {
                                        const float* v = reinterpret_cast<const float*>(
                                            p + (i * kRaysPerProbe + r) * kRayVec4);
                                        const double l = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
                                        sum += l;
                                        if (!(l > 0.0f)) ++black;
                                    }
                                    char c[24];
                                    std::snprintf(c, sizeof(c), "%s%.5f", i ? "," : "", sum / kRaysPerProbe);
                                    means += c;
                                    std::snprintf(c, sizeof(c), "%s%u", i ? "," : "", black);
                                    zeros += c;
                                }
                                PRIMAL_LOG_STREAM(Info, "Render")
                                    << "[F350DDGI_RAYS] frame=" << frameCount_ - 1
                                    << " probes=" << probes << " bytes=" << bytes
                                    << " digest=0x" << std::hex << digest << std::dec
                                    << " mean=" << means << " zeros=" << zeros << std::endl;
                                for (u64 probe = 113; probe <= 120 && probe < probes; ++probe) {
                                    std::string head;
                                    for (u64 r = 0; r < 16; ++r) {
                                        const float* v = reinterpret_cast<const float*>(
                                            p + (probe * kRaysPerProbe + r) * kRayVec4);
                                        const double l = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
                                        const double d = v[3];
                                        char c[40];
                                        std::snprintf(c, sizeof(c), "%s%.4f/%.2f", r ? "," : "", l, d);
                                        head += c;
                                    }
                                    PRIMAL_LOG_STREAM(Info, "Render")
                                        << "[F350DDGI_RAY16] probe=" << probe
                                        << " radiance/distance=" << head << std::endl;
                                }
                                device_->UnmapBuffer(stage);
                            }
                        }
                        device_->DestroyCommandBuffer(ch);
                    }
                    device_->DestroyBuffer(stage);
                }
            }
        }
    }

    // A single completed submission owns the sparse copies. Consume before this frame records.
    if (deferred_samples_ != handles::INVALID_RESOURCE) {
        device_->WaitIdle();
        if (auto* bytes = static_cast<const u8*>(device_->MapBuffer(deferred_samples_))) {
            for (u32 i = 0; i < 2 * samplesPerPhase; ++i) {
                const auto* rgba = reinterpret_cast<const u16*>(bytes + sampleStride * i);
                PRIMAL_LOG_STREAM(Info, "Render") << "[DeferredSamples] frame=" << frameCount_ - 1
                    << " phase=" << (i < samplesPerPhase ? "after-draw" : "before-fusion")
                    << " mrt=" << ((i / samplesPerMrt) % 2) << " point=" << i % samplesPerMrt
                    << " rgba16bits=" << rgba[0] << "," << rgba[1] << "," << rgba[2] << "," << rgba[3]
                    << std::endl;
            }
            static constexpr const char* inputNames[] = {"albedo", "normal", "orm"};
            for (u32 input = 0; input < std::size(inputNames); ++input) {
                if (!(deferred_input_copy_mask_ & (1u << input))) continue;
                for (u32 i = 0; i < samplesPerMrt; ++i) {
                    const u32 entry = 2 * samplesPerPhase + input * samplesPerMrt + i;
                    const u8* bgra = bytes + sampleStride * entry;
                    PRIMAL_LOG_STREAM(Info, "Render") << "[F350DeferredInput] frame=" << frameCount_ - 1
                        << " input=" << inputNames[input] << " point=" << i << " rgba8=" << u32(bgra[2]) << ","
                        << u32(bgra[1]) << "," << u32(bgra[0]) << "," << u32(bgra[3]) << std::endl;
                }
            }
            for (u32 src = 0; src < std::size(giSampleNames); ++src) {
                if (!(gi_sample_mask_ & (1u << src))) continue;
                for (u32 i = 0; i < samplesPerMrt; ++i) {
                    const auto* rgba = reinterpret_cast<const u16*>(bytes + sampleStride *
                        (giSampleOffset + src * samplesPerMrt + i));
                    PRIMAL_LOG_STREAM(Info, "Render") << "[F350GIPixel] frame=" << frameCount_ - 1
                        << " src=" << giSampleNames[src] << " point=" << i << " rgba16bits="
                        << rgba[0] << "," << rgba[1] << "," << rgba[2] << "," << rgba[3];
                }
            }
            for (u32 src = 0; src < std::size(probeSampleNames); ++src) {
                if (!(probe_sample_mask_ & (1u << src))) continue;
                for (u32 i = 0; i < samplesPerMrt; ++i) {
                    float value[4];
                    std::memcpy(value, bytes + sampleStride * probeSampleOffset + sizeof(value) * (src * samplesPerMrt + i), sizeof(value));
                    PRIMAL_LOG_STREAM(Info, "Render") << "[F350ScreenProbe] frame=" << frameCount_ - 1
                        << " source=" << probeSampleNames[src] << " point=" << i << " value="
                        << value[0] << "," << value[1] << "," << value[2] << "," << value[3];
                }
            }
            if (ddgi_sample_mask_ & GIGatherInputs::VolumeSamples) {
                GIGatherInputs::ProbeSamples sample{};
                std::memcpy(&sample, bytes + ddgiSampleOffset, sizeof(sample));
                if (ddgi_sample_mask_ & GIGatherInputs::UpdateListSamples) {
                    const auto& ids = sample.first_updates;
                    const auto& h = sample.first_hit_distances;
                    PRIMAL_LOG_STREAM(Info,"Render") << "[F350DDGIUpdateList] frame=" << frameCount_ - 1
                        << " first=" << ids[0] << "," << ids[1] << "," << ids[2] << "," << ids[3]
                        << " first_probe_hits=" << h.x << "," << h.y << "," << h.z << "," << h.w;
                }
                for (u32 i = 0; i < std::size(sample.near_sh0); ++i) {
                    const bool hasRays = (ddgi_sample_mask_ & GIGatherInputs::FinalizedRays) != 0;
                    for (u32 lane = 0; hasRays && lane < std::size(sample.finalized_ray[i]); ++lane) {
                        const auto& value = sample.finalized_ray[i][lane];
                        PRIMAL_LOG_STREAM(Info, "Render") << "[F350DDGIFinalize] point=" << i
                            << " lane_sample=" << lane << " radiance_distance=" << value.x << ","
                            << value.y << "," << value.z << "," << value.w;
                    }
                    for (const auto& [name, v] : {std::pair{"near_SH0", sample.near_sh0[i]},
                         std::pair{"packed_SH0", sample.packed_sh0[i]}, std::pair{"origin", sample.origins[i]},
                         std::pair{"depth_means", sample.depth_means[i]}}) {
                        PRIMAL_LOG_STREAM(Info, "Render") << "[F350DDGIProbe] point=" << i << " source=" << name
                            << " value=" << v.x << "," << v.y << "," << v.z << "," << v.w;
                    }
                }
            }
            device_->UnmapBuffer(deferred_samples_);
        }
        device_->DestroyBuffer(deferred_samples_);
        deferred_samples_ = handles::INVALID_RESOURCE;
    }


    // R23（D3D12 黑帧分阶段定位）：目标帧的下一帧入口做一次阶段内容 dump
    //（env 门控默认关，仅 D3D12 平台；语义见 R23BlackStageDumpTexture 注）。
    // 此刻目标帧提交已在帧 fence 上完成，G-buffer/延迟光照/融合三缓冲纹理
    // 持目标帧内容；首帧（无上一帧）不适用。
    if (device_->GetPlatform() == RHIPlatform::D3D12) {
        static const bool dumpEnabled = [] {
            const char* v = std::getenv("PRIMAL_D3D12_BLACK_STAGE_DUMP");
            return v && std::strcmp(v, "1") == 0;
        }();
        static const u64 dumpTargetFrame = [] {
            const char* v = std::getenv("PRIMAL_D3D12_BLACK_STAGE_FRAME");
            return v ? std::strtoull(v, nullptr, 10) : 350ull;
        }();
        static bool dumpDone = false;
        if (dumpEnabled && !dumpDone
            && frameCount_ == dumpTargetFrame + 1ull) {
            dumpDone = true;
            auto& gpuDrawStage = nanite::GPUDrivenDrawPipeline::Get();
            const u32 prevSlot = (cbIdx + 2u) % 3u;  // 上一完成帧的三缓冲槽
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[D3D12_BLACK_STAGE] begin frame " << frameCount_
                << " (dumping completed frame " << dumpTargetFrame
                << ", prevSlot=" << prevSlot << ")" << std::endl;
            R23BlackStageDumpTexture(device_, "gbuffer_albedo", gpuDrawStage.GetGBufferAlbedo());
            R23BlackStageDumpTexture(device_, "gbuffer_normal", gpuDrawStage.GetGBufferNormal());
            R23BlackStageDumpTexture(device_, "gbuffer_depth", gpuDrawStage.GetGBufferDepthSampleable());
            if (deferred_module_)
                R23BlackStageDumpTexture(device_, "deferred_out",
                                         deferred_module_->GetOutputTexture(prevSlot));
            // R25 判别扩展：deferred_env（MRT1 环境镜面输出）≠0 而 deferred_out
            // =0 ⟹ PS 在执行、IBL 链活、直射链（shadowVisibility 乘子）归零；
            // 两者皆 0 ⟹ 绘制未落地或采样面整体为零。shadow_vis 直接判定
            // PCSS 可见性纹理（Lo 的乘法因子）是否全零。
            if (deferred_module_)
                R23BlackStageDumpTexture(device_, "deferred_env",
                                         deferred_module_->GetEnvironmentTexture(prevSlot));
            if (shadow_module_)
                R23BlackStageDumpTexture(device_, "shadow_vis",
                                         shadow_module_->GetShadowVisibilityTexture(0));
            if (fusion_module_) {
                // GetIndirectOutput(frame) = 上一完成槽；GetFusionOutput(frame-1)
                // = frame-1 的当帧完成槽——两者都指向目标帧刚写完的纹理。
                R23BlackStageDumpTexture(
                    device_, "fusion_indirect",
                    fusion_module_->GetIndirectOutput(static_cast<u32>(frameCount_)));
                if (frameCount_ >= 1ull) {
                    R23BlackStageDumpTexture(
                        device_, "fusion_composite",
                        fusion_module_->GetFusionOutput(static_cast<u32>(frameCount_ - 1ull)));
                }
            }
            // R27 后处理判别扩展：composite 有内容而最终捕获恒全零（run
            // 44039269520：fusion_composite=0.0149 但 PPM 逐字节零且 SHA 不随
            // composite 变化）——断点在 composite 与捕获之间（TAA compute 链/
            // ToneMapping/FinalBlit 三选一）。taa_output 与 tonemap_output 两行
            // 直接定界：taa=0 → TAA compute 链；taa>0 且 tonemap=0 → ToneMapping；
            // 两者 >0 且捕获=0 → FinalBlit。
            if (frameCount_ >= 1ull) {
                R23BlackStageDumpTexture(
                    device_, "taa_output",
                    PostProcess::GetTAAOutputTexture(static_cast<u32>(frameCount_ - 1ull)));
                R23BlackStageDumpTexture(
                    device_, "tonemap_output",
                    PostProcess::GetToneMappingOutputTexture(static_cast<u32>(frameCount_ - 1ull)));
            }
            // R29：RT1 死因与 shadow 上游定界——
            //  gbuffer_orm：deferred frag ambientLight.w>1.5（探针实测 =2）分支
            //    RT1 = specularIBL·0.35·clamp(orm.x,0,1)，orm SRV 读零即 RT1 零；
            //  shadow_map_c0：ShadowFilter 的 sm 输入（阴影链上游；shadow_vis
            //    在 R27 绑定纠偏后仍零，判 filter 输入侧阴影图是否本身零）。
            R23BlackStageDumpTexture(device_, "gbuffer_orm", gpuDrawStage.GetGBufferORM());
            R23BlackStageDumpTexture(device_, "shadow_map_c0",
                                     gpuDrawStage.GetShadowMap(0, prevSlot));
            // R32：D32 深度原图（blit 源）配对判读——depth 零=光栅/draw 侧死，
            // depth 有而 shadow_map 零=blit 侧死。
            R23BlackStageDumpTexture(device_, "shadow_depth_rt_c0",
                                     gpuDrawStage.GetShadowDepthRenderTarget(0, prevSlot));
            // R32：GI 内容源甄别——fusion_indirect 在 R31 回归全零而其输入绑定
            // 两轮等价（FUSION_SLOTS），direct 判 DDGI/SPGI 哪个内容源死。
            if (screen_probe_pass_ && screen_probe_pass_->IsInitialized())
                R23BlackStageDumpTexture(device_, "spgi_output",
                                         screen_probe_pass_->GetOutputTexture());
            if (ddgi_pass_ && ddgi_pass_->IsInitialized())
                R23BlackStageDumpBufferStats(device_, "ddgi_irradiance",
                                             ddgi_pass_->GetIrradianceBufferLatest(), 1024);
            // R33：GlobalSDF 内容——SPGI/DDGI 的 ray-trace 共同依赖（若零则
            // GI 归零是其级联）；voxelization 本身也是 UAV compute，"UAV 写
            // 全灭"假说的判别点（Texture3D，dump 读 z=0 切片）。
            {
                auto& globalSdf = nanite::GlobalSDF::Get();
                R23BlackStageDumpTexture(device_, "global_sdf", globalSdf.GetGlobalTexture());
            }
            // R35：最小 UAV 写探针（自建资源自建 dispatch，与业务 pass 零
            // 耦合）——非零=引擎 UAV 写活（死写为 pass 级）；零=引擎级失效。
            // 探针/各资源的 GPU VA 由 R39 的 [D3D12_VA] 创建期回显面覆盖
            //（D3D12Texture.cpp，WIN32 侧）。R40：传入 gbuffer albedo 作
            // SRV 读判别源（输出 = 常数 + 采样×0.5）。
            R34UavWriteProbe(device_, gpuDrawStage.GetGBufferAlbedo(),
                             gpuDrawStage.GetShadowDepthRenderTarget(0, prevSlot));
            // R37：RG 命令缓冲内探针读回（blit cmd 内 dispatch+copy，
            // frame ~2 落盘、此时读出）——与 R35 独立 cmd 探针对照：
            //   rg 活+独立活 → 业务死因在各管线自身绑定/输入
            //   rg 零+独立活 → RG 命令缓冲路径的 compute 状态问题
            {
                float rv[16] = {};
                if (gpuDrawStage.ReadRGUavProbe(rv, 16)) {
                    double rgSum = 0.0;
                    for (u32 i = 0; i < 16; ++i) rgSum += rv[i];
                    PRIMAL_LOG_STREAM(Error, "Render")
                        << "[D3D12_BLACK_STAGE] rg_uav_probe first4=("
                        << rv[0] << "," << rv[1] << "," << rv[2] << "," << rv[3]
                        << ") mean16=" << (rgSum / 16.0) << std::endl;
                } else {
                    PRIMAL_LOG_STREAM(Error, "Render")
                        << "[D3D12_BLACK_STAGE] rg_uav_probe not copied yet" << std::endl;
                }
            }
            // R38：blit 转世探针——独立命令缓冲内重跑 ExecuteShadowDepthBlit
            //（管线/set/描述符/barrier 全走正常路径；lightVP 不参与 blit，
            // 单位矩阵占位）。shadow_map_reborn 非零 → 管线/描述符/输入全活，
            // 帧期 RG-cmd dispatch 未生效（RG 提交路径问题）；恒零 →
            // D32→R32 采样链断（SRV/视图格式方向，R24 同族）。
            if (std::getenv("PRIMAL_D3D12_DEFERRED_COPY_WRITE")) {
                CommandBufferHandle rbch = device_->CreateCommandBuffer(CommandQueueType::Graphics);
                if (RHICommandBuffer* rc = GetCommandBuffer(rbch)) {
                    if (rc->Begin()) {
                        gpuDrawStage.ExecuteShadowDepthBlit(rc, 0, prevSlot);
                        if (!(rc->End() && rc->Submit() && rc->WaitForCompletion())) {
                            PRIMAL_LOG_STREAM(Error, "Render")
                                << "[D3D12_BLACK_STAGE] shadow_map_reborn resubmit failed" << std::endl;
                        }
                    }
                }
                device_->DestroyCommandBuffer(rbch);
                R23BlackStageDumpTexture(device_, "shadow_map_reborn",
                                         gpuDrawStage.GetShadowMap(0, prevSlot));
                // R43 三判别器（blit 恒零的收束面——R38 reborn 恒零但全路径
                // 等价重放，唯一未检验面=shadowMap 本体可写性/其 UAV 持久槽
                // 内容/CB 交付）：
                // ①探针管线写 shadowMap——落地（非纯常数）= shadowMap 本体
                //   +其 UAV 持久槽+独立 cmd UAV 写全活，死因收窄到 blit 的
                //   set/管线；恒零 = shadowMap 的 UAV 描述符创建期即坏。
                R34UavWriteProbe(device_, gpuDrawStage.GetGBufferAlbedo(),
                                 gpuDrawStage.GetShadowDepthRenderTarget(0, prevSlot),
                                 gpuDrawStage.GetShadowMap(0, prevSlot), "uav_probe_sm");
                // ②blit 分辨率 CB 的 GPU 侧内容（UPLOAD 直填核对——CBV 读零
                //   会触发 ShadowBlit.hlsl 首行早退=写零像素的精确机制）。
                {
                    rhi::ResourceHandle cbHandle =
                        gpuDrawStage.DebugBlitResolutionCb(0, prevSlot);
                    R23BlackStageDumpBufferStats(device_, "blit_cb_readback",
                                                 cbHandle, 16);
                }
                // ③rg 探针输出纹理本体独立读回（R37 静态 readback 的对账面
                //   ——分离"RG cmd 内写未落地"与"静态 readback 陈旧"）。
                if (gpuDrawStage.GetRGProbeTexture() != rhi::handles::INVALID_RESOURCE)
                    R23BlackStageDumpTexture(device_, "rg_probe_tex",
                                             gpuDrawStage.GetRGProbeTexture());
                // R55：deferred 绘制独立 cmd 重放——R53b reborn 的 graphics
                // 对照（compute 版 reborn 恒零已证，graphics 版未测）。RT0
                // 直转型+手动 RenderPassDesc（物理句柄直绑，零 RG 上下文）+
                // 模块 DebugStandaloneDraw + dump。独立 cmd 活（非零）=RG
                // cmd 上下文问题；恒零=deferred 管线/draw 语义自身问题。
                if (deferred_module_
                    && deferred_module_->GetOutputTexture(prevSlot)
                           != rhi::handles::INVALID_RESOURCE) {
                    rhi::ResourceHandle defOut =
                        deferred_module_->GetOutputTexture(prevSlot);
                    rhi::ResourceBarrier toRT{};
                    toRT.resource = defOut;
                    toRT.beforeState = rhi::ResourceState::Unknown;
                    toRT.afterState = rhi::ResourceState::RenderTarget;
                    toRT.subresource = RHI_ALL_SUBRESOURCES;
                    toRT.queueFamily = 0xFFFFFFFF;
                    CommandBufferHandle dch =
                        device_->CreateCommandBuffer(CommandQueueType::Graphics);
                    if (RHICommandBuffer* rc = GetCommandBuffer(dch)) {
                        if (rc->Begin()) {
                            rc->InsertBarrier(&toRT, 1);
                            rhi::RenderPassDesc rp{};
                            rp.colorAttachments.push_back({
                                .texture = defOut,
                                .loadOp = rhi::LoadAction::DontCare,
                                .storeOp = rhi::StoreAction::Store,
                                .clearValue = { rhi::ClearValue{ math::v4{0, 0, 0, 1} } } });
                            auto envAttachment = rp.colorAttachments[0];
                            envAttachment.texture = deferred_module_->GetEnvironmentTexture(prevSlot);
                            rp.colorAttachments.push_back(envAttachment);
                            rc->BeginRenderPass(rp);
                            // R60：注入 z=8 常数诊断档——全屏常数 0.5 落地
                            // ⟹ fragment 在独立 cmd 内可跑（RG 路径特有）；
                            // 仍零 ⟹ deferred draw 语义自身（PSO/vert/draw
                            // 深挖）。
                            deferred_module_->DebugSetDiagnosticZ(prevSlot, 8.0f);
                            deferred_module_->DebugStandaloneDraw(rc, prevSlot);
                            rc->EndRenderPass();
                            if (!(rc->End() && rc->Submit() && rc->WaitForCompletion())) {
                                PRIMAL_LOG_STREAM(Error, "Render")
                                    << "[D3D12_BLACK_STAGE] deferred_reborn resubmit"
                                       " failed" << std::endl;
                            }
                        }
                    }
                    device_->DestroyCommandBuffer(dch);
                    R23BlackStageDumpTexture(device_, "deferred_reborn", defOut);
                    // R64：CopyBufferToTexture 上传写判别
                    //（PRIMAL_D3D12_DEFERRED_COPY_WRITE=1）——纯资源直写零
                    // 描述符参与（RTV/UAV 持久槽全绕开）：pattern 落地 =
                    // deferred_out 内存本体可写（死因收窄 RTV/draw 执行链，
                    // 与 RTVAUDIT 的三分判配对）；仍零 = 资源内存层死
                    //（placement/residency/别名 → heap 身份审计与 PIX）。
                    // pattern=(0.125,0.0625,0.03125)——fp16 精确可表示且与
                    // R51 哨兵色 (0.25,0.5,0.75)、RTVAUDIT 标志色同款区分。
                    static const bool s_copyWrite = [] {
                        const char* e = std::getenv("PRIMAL_D3D12_DEFERRED_COPY_WRITE");
                        return e && e[0] == '1' && e[1] == '\0';
                    }();
                    if (s_copyWrite) {
                        u32 cw = 0, chh = 0;
                        if (device_->GetTextureSize(defOut, cw, chh) && cw && chh) {
                            rhi::BufferDesc cd{};
                            cd.size = static_cast<u64>(cw) * chh * 8;
                            cd.bindFlags = static_cast<u32>(rhi::BufferUsageFlags::TransferSrc);
                            cd.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
                            rhi::ResourceHandle staging = device_->CreateBuffer(cd);
                            if (staging != rhi::handles::INVALID_RESOURCE) {
                                if (u16* mapped = static_cast<u16*>(
                                        device_->MapBuffer(staging, 0, cd.size))) {
                                    const u16 pat[4] = {R23F16Encode(0.125f),
                                                        R23F16Encode(0.0625f),
                                                        R23F16Encode(0.03125f),
                                                        R23F16Encode(1.0f)};
                                    for (u64 i = 0; i < static_cast<u64>(cw) * chh; ++i)
                                        for (int k = 0; k < 4; ++k)
                                            mapped[i * 4 + k] = pat[k];
                                    device_->UnmapBuffer(staging);
                                    CommandBufferHandle cch = device_->CreateCommandBuffer(
                                        CommandQueueType::Graphics);
                                    bool okCopy = false;
                                    if (RHICommandBuffer* cc = GetCommandBuffer(cch)) {
                                        if (cc->Begin()) {
                                            rhi::ResourceBarrier toDst{};
                                            toDst.resource = defOut;
                                            toDst.beforeState = rhi::ResourceState::Unknown;
                                            toDst.afterState = rhi::ResourceState::CopyDest;
                                            toDst.subresource = RHI_ALL_SUBRESOURCES;
                                            toDst.queueFamily = 0xFFFFFFFF;
                                            cc->InsertBarrier(&toDst, 1);
                                            rhi::BufferTextureCopyRegion cr{};
                                            cr.bufferOffset = 0;
                                            cr.imageSubresource.baseArrayLayer = 0;
                                            cr.imageSubresource.layerCount = 1;
                                            cr.imageOffset = {0, 0, 0};
                                            cr.imageExtent = {cw, chh, 1};
                                            cc->CopyBufferToTexture(staging, defOut, &cr, 1);
                                            rhi::ResourceBarrier backSR{};
                                            backSR.resource = defOut;
                                            backSR.beforeState = rhi::ResourceState::CopyDest;
                                            backSR.afterState = rhi::ResourceState::ShaderResource;
                                            backSR.subresource = RHI_ALL_SUBRESOURCES;
                                            backSR.queueFamily = 0xFFFFFFFF;
                                            cc->InsertBarrier(&backSR, 1);
                                            okCopy = cc->End() && cc->Submit()
                                                     && cc->WaitForCompletion();
                                        }
                                    }
                                    device_->DestroyCommandBuffer(cch);
                                    PRIMAL_LOG_STREAM(Error, "Render")
                                        << "[D3D12_BLACK_STAGE] deferred_copywrite submit "
                                        << (okCopy ? "ok" : "FAILED") << std::endl;
                                    R23BlackStageDumpTexture(device_, "deferred_copywrite",
                                                             defOut);
                                }
                            }
                            device_->DestroyBuffer(staging);
                        }
                    }
                }
            }
            PRIMAL_LOG_STREAM(Error, "Render") << "[D3D12_BLACK_STAGE] end" << std::endl;
        }
    }

    if (targetDesc.size.x > 0 && targetDesc.size.y > 0) {
        target_width_ = targetDesc.size.x;
        target_height_ = targetDesc.size.y;
    }

    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
    const bool sdfView = !strict_debug_capture_ && sdf_visualization_enabled_ &&
        sdf_viz_module_ && sdf_viz_module_->IsInitialized();
    const bool neuralView = !strict_debug_capture_ && neural_debug_enabled_ &&
        neural_debug_module_ && neural_debug_module_->IsInitialized();
    const bool wants_gbuffer = gpuDraw.GetRenderMode() != nanite::GPURenderMode::VisibilityBufferOnly;
    const bool deferredView = wants_gbuffer && deferred_module_ && final_blit_module_;
    FrameCommand prefix{cmd};
    {
        cpu_stall_audit::Scope phase("render.update_per_frame");
        geometry_frame_deferred_ = !UpdatePerFrame(scene, view, deferredView && !sdfView && !neuralView, cbIdx,
                                                    allowBatchRetry ? &prefix : nullptr);
        if (geometry_frame_deferred_) return;
    }
    if (deferBudgets) AdvanceGIBudgets();
    if (world_lights_enabled_) RefreshLightingHistory();

    // --- Editor mode: lightweight forward rendering ---
    if (editor_mode_ && forward_renderer_) {
        // Sync entities to RenderScene
        if (model_lods_.empty()) {
            SyncEntitiesToRenderScene(scene);
        }
        forward_renderer_->SetRenderScene(&scene);
        // Strict captures exclude the editor's wire overlays.
        if (strict_debug_capture_) {
            forward_renderer_->ClearGeometryEntities();
        } else if (!geometry_entity_ids_.empty()) {
            forward_renderer_->SetGeometryEntities(geometry_entity_ids_);
        }
        forward_renderer_->Render(cmd, view_matrix_, proj_matrix_, camera_position_,
                                  target, cbIdx % 3, targetDesc.format, {target_width_, target_height_},
                                  strict_debug_capture_ ? &debug_view_drawn_ : nullptr);
        if (!strict_debug_capture_ && ui_overlay_module_ && ui_overlay_module_->HasContent())
            ui_overlay_module_->Render(cmd, target, cbIdx, target_width_, target_height_, targetDesc.format);

        // PCG SDF: dispatch voxelization via data_provider_ when set (Strategy
        // pattern). This mirrors the path in Render() at line ~1644 but for
        // the RenderWithCommandBuffer entrypoint used by TestPCGScatter.
        auto& gsdf = nanite::GlobalSDF::Get();
        if (auto* provider = gsdf.GetDataProvider();
            pcg_sdf_readback_initialized_ && gsdf.IsInitialized() && provider && provider->IsReady()) {
            gsdf.DispatchVoxelization(cmd, 0, cbIdx);
        }

        if (borrowed_light_slots_) {
            light_recording_ = lightRecording;
            borrowed_slot_ = cbIdx;
        }
        frameCount_++;
        // Frame boundary: drain deferred-destroy queue from GPUMesher.
        pcg::GPUMesher::Get().DrainDeferredDestroys();
        scene.ClearTombstonedStreamingMeshes();
        return;
    }

    recorded_temporal_ = true;
    if (gpuDraw.IsInitialized() && !gpuDraw.IsDagStreaming() && scene_snapshot_ && !gpuDraw.UpdateMergedSkinning(*scene_snapshot_)) {
        RejectNaniteRecording(cbIdx);
        return;
    }

    // RWCB records the GBuffer immediately, before building the postprocess
    // graph. Select this draw's jitter here, including the first replay frame.
    const bool legacyPostRWCB = std::getenv("PRIMAL_LEGACY_POST") != nullptr;
    const bool taaOffRWCB = std::getenv("TAA_OFF") != nullptr;

    if (gpuDraw.IsInitialized() && scene_snapshot_) {
        gpuDraw.SetViewMode(view_mode_);
        gpuDraw.SetJitterEnabled(deferredView && !sdfView && !neuralView && !legacyPostRWCB &&
                                 !taaOffRWCB && taa_jitter_enabled_ && !fluid_preview_studio_);
    }

    // Culling
    if (!prefix.batchesRecorded && culling_pipeline_ && scene_snapshot_ && gpuDraw.IsInitialized()) {
        cpu_stall_audit::Scope phase("render.culling");
        const auto jitter = gpuDraw.RasterJitterNDC(static_cast<u32>(frameCount_), jitter_sample_offset_);
        const bool ok = batch_main_view_
            ? culling_pipeline_->ExecuteBatched(cmd, *scene_snapshot_, view_matrix_, proj_matrix_, cbIdx, jitter)
            : culling_pipeline_->Execute(cmd, *scene_snapshot_, view_matrix_, proj_matrix_, streaming_manager_, cbIdx, jitter);
        if (!ok) {
            RejectNaniteRecording(cbIdx);
            return;
        }
    }

    // GPU Draw (GBuffer)
    if (gpuDraw.IsInitialized() && scene_snapshot_) {
        auto cullingResults = culling_pipeline_
            ? culling_pipeline_->GetResults()
            : nanite::CullingResults{};
        cpu_stall_audit::Scope phase("render.gpu_draw_record");
        if (!gpuDraw.Execute(cmd, *scene_snapshot_, view_matrix_, proj_matrix_,
                             cullingResults, static_cast<u32>(frameCount_), cbIdx,
                             meshlet_page_draw_ ? streaming_manager_ : nullptr, jitter_sample_offset_,
                             RequiresNaniteVisibility())) {
            RejectNaniteRecording(cbIdx);
            return;
        }
        recorded_nanite_draw_ = cmd;
        // RenderWithCommandBuffer bypasses BuildRenderGraph's NaniteSceneRender
        // callback.  Refresh the opt-in child at the same point here, after
        // GPUDrivenDraw has created/rebuilt its real borrowed buffers and before
        // the DDGI AddPass calls below record their descriptors.
        if (!RefreshDDGIFirstNativeNormalSources())
            std::abort();
        if (!RefreshDDGIAnalyticFirstRhoSources())
            std::abort();
    }

    // T4.6.5 part 35.5: Build HZB from this frame's GBuffer depth. The
    // non-Editor path was missing this — Culling samples hzb_texture_ in
    // Stage5 occlusion, but without BuildHZB the texture contained only
    // the initialization-time allocation (uninitialized/stale data).
    // Result: false-occlusion of mid-frustum geometry (pillars, cloth) that
    // varied frame-to-frame because the stale HZB never matched the live
    // scene. BuildHZB writes nearest-depth mip chain via MIN filter so
    // next frame's Stage5 has correct occluder depths.
    if (hzb_system_ && hzb_system_->IsReady() && gpuDraw.IsInitialized() && scene_snapshot_) {
        if (!BuildMainHZB(cmd, cbIdx % 3)) {
            RejectNaniteRecording(cbIdx);
            return;
        }
        if (culling_pipeline_ && culling_pipeline_->NeedsHzbOcclusionPass2()) {
            if (!culling_pipeline_->ExecuteHzbOcclusionPass2(cmd, *scene_snapshot_, view_matrix_, proj_matrix_, cbIdx) ||
                !gpuDraw.Execute(cmd, *scene_snapshot_, view_matrix_, proj_matrix_, culling_pipeline_->GetResults(),
                                 static_cast<u32>(frameCount_), cbIdx, meshlet_page_draw_ ? streaming_manager_ : nullptr,
                                 jitter_sample_offset_, RequiresNaniteVisibility()) ||
                !BuildMainHZB(cmd, cbIdx, 1)) {
                RejectNaniteRecording(cbIdx);
                return;
            }
        }
    }

    // GlobalSDF voxelization — fill SDF cascades from Nanite mesh data so
    // DDGI can do SDF ray tracing. Must run AFTER gpuDraw.Execute (mesh
    // buffers populated) and BEFORE DDGI trace.
    {
        auto& globalSDF = nanite::GlobalSDF::Get();
        if (globalSDF.IsInitialized() && globalSDF.IsVoxelizationReady()) {
            nanite::SDFVoxelizationResources voxResources;
            voxResources.vertex_buffer = gpuDraw.GetGlobalVertexBuffer();
            voxResources.meshlet_buffer = gpuDraw.GetGlobalMeshletBuffer();
            voxResources.meshlet_vertices_buffer = gpuDraw.GetGlobalMeshletVerticesBuffer();
            voxResources.meshlet_triangles_buffer = gpuDraw.GetGlobalMeshletTrianglesBuffer();
            voxResources.instance_data_buffer = gpuDraw.GetVoxelInstanceBuffer();
            voxResources.num_instances = scene_snapshot_ ? static_cast<u32>(scene_snapshot_->ActiveInstances().size()) : 0;
            globalSDF.SetVoxelizationResources(voxResources);

            for (u32 c = 0; c < globalSDF.GetConfig().cascade_count; ++c) {
                if (globalSDF.CascadeNeedsVoxelization(c)) {
                    globalSDF.DispatchVoxelization(cmd, c, cbIdx, VoxelizationInput(gpuDraw, scene_snapshot_.get()));
                    recorded_voxelization_ = true;
                }
            }
        }
    }

    // ========================================================================
    // SDF Visualization early-out: when toggled on, skip the entire
    // GBuffer/Deferred/Fusion pipeline and render ONLY the fullscreen SDF
    // ray-march pass. This avoids resource-state conflicts with passes whose
    // outputs would otherwise have no downstream consumer.
    // ========================================================================
    if (sdfView) {
        renderGraph_->Clear(bufferIndex);
        auto& graph = *renderGraph_;

        SDFVisualizationInputs vizIn;
        vizIn.backbuffer_rg = graph.ImportResource("BackBuffer", target);
        vizIn.current_buffer_index = cbIdx;
        vizIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
        vizIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
        vizIn.camera_position = { camera_position_.x, camera_position_.y,
                                  camera_position_.z, 0.0f };
        vizIn.view_matrix = view_matrix_;
        vizIn.proj_matrix = proj_matrix_;
        vizIn.light_direction = { settings_.lighting.light_direction.x,
                                  settings_.lighting.light_direction.y,
                                  settings_.lighting.light_direction.z, 0.0f };
        vizIn.light_intensity = 3.0f;
        // Use offline SDF if available; otherwise fall back to GlobalSDF cascades.
        if (has_offline_sdf_) {
            vizIn.use_offline_sdf = true;
            vizIn.offline_sdf_texture = offline_sdf_texture_;
            vizIn.offline_sdf_origin = offline_sdf_origin_;
            vizIn.offline_sdf_extent = offline_sdf_extent_;
            vizIn.offline_sdf_resolution = offline_sdf_resolution_;
        }
        sdf_viz_module_->AddPass(graph, vizIn);

        graph.Compile();
        graph.Execute(cmd);
        AuditGraphTiming(graph, frameCount_, "with_command_buffer");
        ReportGraphPassTimes(graph);
        stats_.passExecutionTimes = graph.GetPassExecutionTimes();
        stats_.timestampRecordingSequence = graph.GetTimestampRecordingSequence();
        stats_.timestampResolvedSequence = graph.GetTimestampResolvedSequence();
        stats_.timestampResultsFresh = graph.HasFreshTimestampResults();
        stats_.timestampQueryReadOk = graph.WasTimestampQueryReadSuccessful();
        stats_.timestampQueryReadCpuMs = graph.GetTimestampQueryReadCpuMs();
        stats_.timestampReadMin = graph.GetTimestampReadMin();
        stats_.timestampReadMax = graph.GetTimestampReadMax();
        stats_.timestampPreviousBound = graph.GetTimestampPreviousBound();
        return;
    }

    // ========================================================================
    // Neural debug early-out (PRIMAL_NEURAL_DEBUG=1): fullscreen hash-encode +
    // MLP inference view, same early-out shape as the SDF visualization above.
    // ========================================================================
    if (neuralView) {
        renderGraph_->Clear(bufferIndex);
        auto& graph = *renderGraph_;

        NeuralDebugInputs ndIn;
        ndIn.backbuffer_rg = graph.ImportResource("BackBuffer", target);
        ndIn.current_buffer_index = cbIdx;
        ndIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
        ndIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
        neural_debug_module_->AddPass(graph, ndIn);

        graph.Compile();
        graph.Execute(cmd);
        AuditGraphTiming(graph, frameCount_, "with_command_buffer");
        ReportGraphPassTimes(graph);
        stats_.passExecutionTimes = graph.GetPassExecutionTimes();
        stats_.timestampRecordingSequence = graph.GetTimestampRecordingSequence();
        stats_.timestampResolvedSequence = graph.GetTimestampResolvedSequence();
        stats_.timestampResultsFresh = graph.HasFreshTimestampResults();
        stats_.timestampQueryReadOk = graph.WasTimestampQueryReadSuccessful();
        stats_.timestampQueryReadCpuMs = graph.GetTimestampQueryReadCpuMs();
        stats_.timestampReadMin = graph.GetTimestampReadMin();
        stats_.timestampReadMax = graph.GetTimestampReadMax();
        stats_.timestampPreviousBound = graph.GetTimestampPreviousBound();
        return;
    }

    // After draw: Shadow + Deferred + FinalBlit via RenderGraph.
    // T4.6.5 part 39: GBuffer path requires Stage3 to have populated the
    // GBuffer RTs. In VisibilityBufferOnly mode, skip the entire block and
    // fall through to the resolve-output blit instead.
    // [PassDebugView/RG] blitBackbufferRG 跨 if/else 两分支共享（探针球 overlay
    // 与 pass view 都依赖），声明提升到分支选择之前。
    RGResourceHandle blitBackbufferRG{};
    if (deferredView) {
        renderGraph_->Clear(bufferIndex);
        auto& graph = *renderGraph_;

        // Import GBuffer under unique names — same pattern as BuildRenderGraph
        auto gbufferAlbedoDL = graph.ImportResource("GBufferAlbedo_DL", gpuDraw.GetGBufferAlbedo());
        auto gbufferNormalDL = graph.ImportResource("GBufferNormal_DL", gpuDraw.GetGBufferNormal());
        auto gbufferORMDL = graph.ImportResource("GBufferORM_DL", gpuDraw.GetGBufferORM());
        auto gbufferDepthDL = graph.ImportResource("GBufferDepth_DL", gpuDraw.GetGBufferDepthSampleable());


        const auto viewportLighting = world_lights_enabled_ ? settings_.lighting :
            ResolveViewportLighting(scene, settings_.lighting);
        math::v3 lightDir = Normalize(viewportLighting.light_direction);
        ShadowMapInputs shadowIn;
        const bool shadows = settings_.quality.IsPassEnabled(RenderPassID::Shadow);
        const u32 worldSun = shadows ? SelectWorldSun(lightDir, shadowIn, cbIdx) : u32_invalid_id;

        // Shadow Map
        ShadowMapOutputs shadowOut{};
        if (shadows && shadow_module_ && NeedsShadowCascades(cbIdx)) {
            if (!shadow_module_->EnsureCascades()) {
                DiscardCurrentRecording(cbIdx);
                requires_recording_rebuild_ = true;
                return;
            }
            shadowIn.gpu_draw_pipeline = &gpuDraw;
            shadowIn.scene_snapshot = scene_snapshot_.get();
            shadowIn.camera_position = camera_position_;
            shadowIn.view_matrix = view_matrix_;
            shadowIn.proj_matrix = proj_matrix_;
            shadowIn.light_direction = lightDir;
            shadowIn.sun_angular_diameter_deg = settings_.lighting.sun_angular_diameter_deg;
            shadowIn.current_buffer_index = cbIdx;
            shadowIn.shadow_quality = settings_.quality.shadow_quality;
        // T8.13: shadow softness knobs (Hard=0 / PCF=1 / PCSS=2).
        if (const char* e = std::getenv("SHADOW_QUALITY")) {
            shadowIn.shadow_quality = (lumen::ShadowQuality)atoi(e);
        }
            shadowOut = shadow_module_->AddPasses(graph, shadowIn);
        }
        const auto worldLights = UploadWorldLights(graph, cbIdx, nullptr, worldSun, shadowOut);
        if (!PrepareWorldLighting(worldLights, cbIdx)) {
            DiscardCurrentRecording(cbIdx);
            requires_recording_rebuild_ = true;
            PRIMAL_LOG_STREAM(Error, "Render") << "[WorldLights] incomplete slot upload";
            return;
        }

        // Deferred here precedes SSAO and may consume the previously submitted output.
        ResizeSSAOForGBuffer(graph, gpuDraw.GetGBufferNormal(), gpuDraw.GetGBufferDepthSampleable());
        // Deferred Lighting — lightPos = direction TO light = -lightDir
        DeferredLightingInputs deferredIn;
        deferredIn.gpu_draw_pipeline = &gpuDraw;
        // This path shades before generating this frame's AO filter.
        if (!camera_cut_this_frame_ && NeedsScreenSpaceAO() && ssao_pass_ &&
            (!ssao_pass_->IsTransientRequested() || ssao_pass_->HasSubmittedFilter())) {
            deferredIn.ssao_pass = ssao_pass_.get();
            if (ssao_pass_->IsTransientRequested()) {
                deferredIn.ssao_rg = graph.ImportResource("LumenSSAO_Filter", ssao_pass_->GetFilterTexture(),
                                                         ResourceState::ShaderResource);
                graph.GetResource(deferredIn.ssao_rg)->AddFlag(RGResourceFlags::SubmissionTracked);
            }
        }
        deferredIn.measured_environment_visibility=EnvironmentVisibilityRequested(device_);
        deferredIn.view_matrix = view_matrix_;
        deferredIn.proj_matrix = proj_matrix_;
        deferredIn.camera_position = camera_position_;
        deferredIn.light_pos = math::v4{-lightDir.x, -lightDir.y, -lightDir.z, 0.0f};
        deferredIn.light_color = viewportLighting.light_color;
        deferredIn.cascade_splits = settings_.lighting.cascade_splits;
        deferredIn.shadow_matrix0 = shadowOut.shadow_matrix[0];
        deferredIn.shadow_matrix1 = shadowOut.shadow_matrix[1];
        deferredIn.shadow_matrix2 = shadowOut.shadow_matrix[2];   // P4.2
        deferredIn.shadow_matrix3 = shadowOut.shadow_matrix[3];   // P4.2
        deferredIn.raster_frame = static_cast<u32>(frameCount_);
        deferredIn.current_buffer_index = cbIdx;
        deferredIn.world_lights = worldLights;
        deferredIn.shadow_visibility_rg = shadowOut.shadow_visibility_rg;
        deferredIn.shadow_visibility_tex = shadowOut.shadow_visibility_tex;
        // VSM: blurred moments + mode flag (shader falls back to the R8
        // visibility path when vsm_enabled is false).
        deferredIn.vsm_enabled = shadowOut.vsm_enabled;
        for (u32 cascade = 0; cascade < 4; ++cascade) {
            deferredIn.shadow_moments_rg[cascade] = shadowOut.shadow_moments_rg[cascade];
            deferredIn.shadow_moments_tex[cascade] = shadowOut.shadow_moments_tex[cascade];
        }
        deferredIn.shadow_translucent_rg = shadowOut.shadow_translucent_rg;   // P4.1
        deferredIn.shadow_translucent_tex = shadowOut.shadow_translucent_tex; // P4.1
        deferredIn.gbuffer_albedo_rg = gbufferAlbedoDL;
        deferredIn.gbuffer_normal_rg = gbufferNormalDL;
        deferredIn.gbuffer_orm_rg = gbufferORMDL;
        deferredIn.gbuffer_depth_rg = gbufferDepthDL;
        // sun-audit P2 第二步: 探针深度可见性输入（PRIMAL_PROBE_OCC 变体）
        if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
            deferredIn.probe_depth_buf = ddgi_pass_->GetDepthBufferBySlot(cbIdx);  // 槽号（swapchain 环），诊断变体
            const auto& vol = ddgi_pass_->GetVolumeData();
            deferredIn.probe_origin_spacing = math::v4{
                vol.ProbeOrigin.x, vol.ProbeOrigin.y, vol.ProbeOrigin.z, vol.ProbeSpacing};
            deferredIn.probe_counts = math::v4{
                float(vol.ProbeCounts[0]), float(vol.ProbeCounts[1]),
                float(vol.ProbeCounts[2]),
                float(vol.ProbeCounts[0] * vol.ProbeCounts[1] * vol.ProbeCounts[2])};
        }
        auto deferredOut = deferred_module_->AddPasses(graph, deferredIn);
        static const bool sampleDeferred = std::getenv("PRIMAL_DEFERRED_SAMPLES") != nullptr;
        if (sampleDeferred && frameCount_ == 350 && (device_->GetPlatform() == RHIPlatform::D3D12 ||
                                                     device_->GetPlatform() == RHIPlatform::Vulkan)) {
            BufferDesc desc{};
            deferred_input_copy_mask_ = 0;
            gi_sample_mask_ = probe_sample_mask_ = 0;
            ddgi_sample_mask_ = 0;
            const size_t giSamples = std::getenv("PRIMAL_F350_GI_BINDINGS") ? std::size(giSampleNames) * samplesPerMrt : 0;
            desc.size = (giSampleOffset + giSamples) * sampleStride;
            if (giSamples) desc.size = ddgiSampleOffset + sizeof(GIGatherInputs::ProbeSamples);
            desc.memoryUsage = GPUMemoryUsage::Readback;
            desc.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
            deferred_samples_ = device_->CreateBuffer(desc);
        }
        auto sampleAttachments = [&](bool beforeFusion) {
            if (deferred_samples_ == handles::INVALID_RESOURCE) return;
            struct Samples { RGResourceHandle textures[5]; };
            graph.AddPass<Samples>(beforeFusion ? "DeferredSamplesBeforeFusion" : "DeferredSamplesAfterDraw",
                RGPassType::Copy, RGPassCategory::Copy,
                [&](Samples& d, RenderGraphBuilder& b) {
                    b.SideEffect();
                    d.textures[0] = b.Read(deferredOut.deferred_output_rg, ResourceState::CopySource);
                    d.textures[1] = b.Read(deferredOut.environment_specular_rg, ResourceState::CopySource);
                    if (!beforeFusion) {
                        d.textures[2] = b.Read(gbufferAlbedoDL, ResourceState::CopySource);
                        d.textures[3] = b.Read(gbufferNormalDL, ResourceState::CopySource);
                        d.textures[4] = b.Read(gbufferORMDL, ResourceState::CopySource);
                    }
                },
                [this, cbIdx, beforeFusion](const Samples& d, RenderGraphContext& ctx) {
                    for (u32 index = 0; index < (beforeFusion ? 2u : 5u); ++index) {
                        auto* res = ctx.graph->GetResource(d.textures[index]);
                        if (!res) continue;
                        auto tex = res->GetPhysicalHandle();
                        u32 w = 0, h = 0;
                        if (!device_->GetTextureSize(tex, w, h) || !w || !h) continue;
                        const bool input = index >= 2;
                        if (input && device_->GetTextureFormat(tex) != DataFormat::BGRA8_UNorm) continue;
                        const u32 base = input ? 2 * samplesPerPhase + (index - 2) * samplesPerMrt
                                               : (beforeFusion ? samplesPerPhase : 0) + index * samplesPerMrt;
                        BufferTextureCopyRegion regions[samplesPerMrt]{};
                        for (u32 i = 0; i < samplesPerMrt; ++i) {
                            auto& region = regions[i];
                            region.bufferOffset = sampleStride * (base + i);
                            region.imageSubresource.layerCount = 1;
                            region.imageOffset = {s32(w * deferredPixels[i][0] / 2560), s32(h * deferredPixels[i][1] / 1440), 0};
                            region.imageExtent = {1,1,1};
                        }
                        if (input) {
                            deferred_input_copy_mask_ |= 1u << (index - 2);
                            PRIMAL_LOG_STREAM(Info, "Render") << "[F350DeferredInput] frame=" << frameCount_
                                << " slot=" << cbIdx << " binding=" << index << " tex=" << tex << " mip=0 layer=0";
                        } else {
                            PRIMAL_LOG_STREAM(Info, "Render") << "[DeferredSamples] frame=" << frameCount_
                                << " slot=" << cbIdx << " phase=" << (beforeFusion ? "before-fusion" : "after-draw")
                                << " mrt=" << index << " tex=" << tex << " mip=0 layer=0 pso="
                                << deferred_module_->GetPipeline() << " layout=" << deferred_module_->GetPipelineLayout()
                                << " set=" << deferred_module_->GetDescriptorSet(cbIdx) << std::endl;
                        }
                        ctx.cmdBuffer->CopyTextureToBuffer(tex, deferred_samples_, regions, samplesPerMrt);
                    }
                });
        };
        sampleAttachments(false);


        // Lightmap 互斥判定（v4 转正，twin 站点同步，见 BuildRenderGraph
        // Step 4 后同名块含根因定罪与修复说明）：lightmap 激活即互斥（用户
        // 定调"Lumen 不能和 lightmap 共存"），Lumen 区整体不挂、composite
        // 以 deferred 直射输出为底图、UV pass 后追加编码器切换 flush
        //（FrameInputs::encoder_flush）。PRIMAL_LIGHTMAP_COEXIST=1 保留并存
        // 旧形态作 A/B 诊断。UpdateFrame 幂等。
        const bool lmMutex = LightmapExclusive();

        // P1-B（sponza-gap-audit §4.2）: 世界空间定点 HDR 探针（RWCB 路径，
        // P3 修订：接入点改挂 TAA 解析后的最终 HDR（hdrCleanRWCB），
        // 逐级能量链审计以 GI_ALL_OFF / GI_ISOLATE 消融驱动）。
        // 相机锁定 ⇒ 固定屏幕点即固定世界点。PRIMAL_GI_PROBE=1 时在
        // frame 120/360/1202 用一次性命令缓冲把融合后 HDR 输出的三个探针点
        // （audit measurements ROI 中心 ×2 render scale）读回并打 log
        // （线性 HDR，非显示编码）。SC_DUMP_CARDS 同款 one-shot 模式。
        if (gi_probe_enabled_) {
            const u32 probeFrame = static_cast<u32>(frameCount_);
            if (probeFrame == 122 || probeFrame == 362 || probeFrame == 1202) {
                // P3 修订: 源 = 上一帧 TAA 解析后的最终 HDR（锁定相机下等价）。
                ResourceHandle physTex = probe_taa_output_phys_;

                rhi::RHIDeviceBase* dev = &graph.GetDevice();
                auto ch = dev->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
                auto* c2 = rhi::GetCommandBuffer(ch);
                if (c2) {
                        BufferDesc pb{};
                        pb.size = 64;
                        pb.type = BufferType::Raw;
                        pb.bindFlags = (u32)rhi::BufferUsageFlags::TransferDst;
                        pb.memoryUsage = GPUMemoryUsage::Readback;
                        ResourceHandle stage = dev->CreateBuffer(pb);
                        if (stage == handles::INVALID_RESOURCE) { dev->DestroyCommandBuffer(ch); }
                        else {
                            c2->Begin();
                            rhi::BufferTextureCopyRegion regions[3];
                            // 点位标定（display 720p → render ×2）：
                            //  arch_sunlit  (150,20)  显示亮度 ~166（日照拱顶亮带）
                            //  floor_sunlit (760,655) 显示亮度 ~239（日照地面亮带）
                            //  right_dark   (982,297) 显示亮度 ~56（暗拱间接光区）
                            const u32 px[3][2] = { {300, 40}, {1520, 1310}, {1964, 594} };
                            for (u32 i = 0; i < 3; ++i) {
                                regions[i].bufferOffset = i * 16;
                                regions[i].imageSubresource.mipLevel = 0;
                                regions[i].imageSubresource.layerCount = 1;
                                regions[i].imageOffset = {static_cast<s32>(px[i][0]), static_cast<s32>(px[i][1]), 0};
                                regions[i].imageExtent = {1, 1, 1};
                            }
                            c2->CopyTextureToBuffer(physTex, stage, regions, 3);
                            c2->End(); c2->Submit(); c2->WaitForCompletion();
                            if (void* p = dev->MapBuffer(stage, 0, 64)) {
                                const u16* v = static_cast<const u16*>(p);
                                auto f16 = [](u16 h) {
                                    u32 sign = (h & 0x8000u) << 16, expo = (h & 0x7C00u) >> 10, man = h & 0x03FFu;
                                    u32 bits;
                                    if (expo == 0) bits = sign;
                                    else if (expo == 31) bits = sign | 0x7F800000u | (man << 13);
                                    else bits = sign | ((expo - 15u + 127u) << 23) | (man << 13);
                                    float f; std::memcpy(&f, &bits, 4); return f;
                                };
                                PRIMAL_LOG_STREAM(Info, "Render")
                                    << "[GI-PROBE] frame=" << probeFrame
                                    << " archHDR=(" << f16(v[0]) << "," << f16(v[1]) << "," << f16(v[2]) << ")"
                                    << " rightArchHDR=(" << f16(v[4]) << "," << f16(v[5]) << "," << f16(v[6]) << ")"
                                    << " floorHDR=(" << f16(v[8]) << "," << f16(v[9]) << "," << f16(v[10]) << ")"
                                    << std::endl;
                                dev->UnmapBuffer(stage);
                            }
                            dev->DestroyBuffer(stage);
                        }
                    dev->DestroyCommandBuffer(ch);
                }
            }
        }

        // --- SSAO ---
        lumen::LumenSSAOOutput ssaoOut{};
        if (ssao_pass_ && ssao_pass_->IsInitialized() && NeedsScreenSpaceAO()) {
            auto gbufferNormalSSAO = graph.ImportResource("GBufferNormal_SSAO", gpuDraw.GetGBufferNormal());
            auto gbufferDepthSSAO = graph.ImportResource("GBufferDepth_SSAO", gpuDraw.GetGBufferDepthSampleable());
            lumen::SSAOCameraData camData{};
            camData.view_matrix = view_matrix_;
            camData.proj_matrix = proj_matrix_;
            camData.prev_view_matrix = prev_view_matrix_;   // A10: true previous-frame VP
            camData.prev_proj_matrix = prev_proj_matrix_;
            camData.frame_index = static_cast<u32>(frameCount_);
            camData.delta_time = settings_.advanced.delta_time_override;
            ssaoOut = ssao_pass_->AddPass(graph, gbufferNormalSSAO, gbufferDepthSSAO, camData, cbIdx);
        }
        if (p0rg::active) p0rg::Gate(&graph, ssao_pass_ && ssao_pass_->IsInitialized(),
            ssaoOut.ssao_output.IsValid(), ssao_pass_ ? ssao_pass_->GetFilterTexture() : handles::INVALID_RESOURCE);

        // --- Surface Cache ---
        RGResourceHandle scLightingRG;
        RGResourceHandle scNodirectRG;   // [E0-B]
        u32 giFrameT = GIFrame(static_cast<u32>(frameCount_));
        if (!lmMutex && surface_cache_pass_ && surface_cache_pass_->IsInitialized()) {
            lumen::SurfaceCacheFrameData frameData{};
            frameData.camera_position = {camera_position_.x, camera_position_.y, camera_position_.z};
            frameData.frame_index = static_cast<u32>(frameCount_);
            // sun-audit §7 P1: 与 BuildRenderGraph 站点统一——旧代码在这里把
            // 备用 SC 阳光写成 ddgi_light_color（比主路径 light_color 高
            // 1.5×），是两条 RenderGraph 站点漂移的实锤。现在两个站点都走
            // FillSurfaceCacheSunLight。
            FillSurfaceCacheSunLight(frameData, settings_, current_scene_, world_lights_enabled_, worldLights);
            frameData.inv_view_projection = Inverse(proj_matrix_ * view_matrix_);
            frameData.render_width  = render_width_;
            frameData.render_height = render_height_;
            frameData.gbuffer_depth  = gpuDraw.GetGBufferDepthSampleable();
            frameData.gbuffer_albedo = gpuDraw.GetGBufferAlbedo();
            frameData.gbuffer_normal = gpuDraw.GetGBufferNormal();
            // Probe-fed indirect — see the BuildRenderGraph twin site.
            // Phase 1d: 槽位单一事实源 DDGISlotMap.h。
            if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
                const auto ddgiSlots = lumen::DDGISlotsForFrame(static_cast<u32>(frameCount_));
                const auto& vol = ddgi_pass_->GetVolumeData();
                frameData.ddgi_irradiance = ddgi_pass_->GetIrradianceBufferBySlot(ddgiSlots.previousIndex);
                // C 系列：同槽位探针深度（twin 站点同步）。
                frameData.ddgi_depth = ddgi_pass_->GetDepthBufferBySlot(ddgiSlots.previousIndex);
                // GI 根治 Phase 3.2: 同源 openSky 统计（twin 站点同步）。
                frameData.ddgi_opensky = ddgi_pass_->GetOpenSkyBuffer();
                if (ddgi_pass_->UsesMeasuredVisibility() && ddgi_pass_->GetLastUpdateCount() &&
                    vol.SdfVoxelSizes[2].w == 1.0f &&
                    frameData.frame_index && vol.FrameIndex == frameData.frame_index - 1u)
                    frameData.ddgi_relocated_origins = ddgi_pass_->GetRelocatedOriginsBuffer();
                frameData.ddgi_origin = {vol.ProbeOrigin.x, vol.ProbeOrigin.y, vol.ProbeOrigin.z};
                frameData.ddgi_spacing = vol.ProbeSpacing;
                frameData.ddgi_counts[0] = vol.ProbeCounts[0];
                frameData.ddgi_counts[1] = vol.ProbeCounts[1];
                frameData.ddgi_counts[2] = vol.ProbeCounts[2];
                // C1-H3 hardening — see the BuildRenderGraph twin site.
                frameData.ddgi_valid =
                    (frameData.ddgi_irradiance != handles::INVALID_RESOURCE) ? 1u : 0u;
            }
            // G2 capture 侧（2026-09-16）: 同 site 1——PCSS 深度供卡片
            // 直射可见性
            for (u32 c = 0; c < 4; ++c) {
                frameData.shadow_depth[c] = shadowOut.shadow_depth_rg[c];
                frameData.shadow_matrices[c] = shadowOut.shadow_matrix[c];
            }
            frameData.shadow_cascade_count = shadowOut.shadow_cascade_count;

            ResourceHandle nullLightBuf{handles::INVALID_RESOURCE};
            // Reserve before SurfaceCachePrepare can register its first descriptor write.
            if (borrowed_light_slots_) {
                const auto& completed = device_->FrameSlotCompletions();
                if (!light_slots_.Begin(completed, static_cast<u32>(frameCount_), cbIdx, cmdHandle, signalFence)) {
                    DiscardCurrentRecording(cbIdx);
                    requires_recording_rebuild_ = true;
                    PRIMAL_LOG_STREAM(Error, "Render") << "[SurfaceCache] light slot not available";
                    return;
                }
                light_recording_ = lightRecording;
                borrowed_slot_ = cbIdx;
            }
            // T8.12: card-view capture — this path never had the wiring (the
            // BuildRenderGraph twin site has it). With card view enabled the
            // screen-space gather inside AddPass is disabled, so without this
            // the atlas keeps AtlasInit seed values (flat gray albedo / +Z
            // normals) forever.
            if (surface_cache_pass_->IsCardViewEnabled() && scene_snapshot_) {
                surface_cache_pass_->AddCardCapturePasses(graph, *scene_snapshot_, static_cast<u32>(frameCount_),
                    worldLights.immutable_material != handles::INVALID_RESOURCE ? worldLights.scene_epoch : 0, lightRecording);
            }
            giFrameT = GIFrame(static_cast<u32>(frameCount_));
            {
                lumen::SurfaceCacheFrameData frameDataGi = frameData;
                frameDataGi.gi_frame = giFrameT;
                frameDataGi.lighting_needed = NeedsSurfaceLighting();
                recorded_surface_cache_ = true;
                const auto scOut = surface_cache_pass_->AddPass(graph, RGResourceHandle{}, nullLightBuf,
                    frameDataGi, static_cast<u32>(frameCount_), lightRecording);
                sc_pass_available_this_frame_ = scOut.lighting_atlas.IsValid();
                if (borrowed_light_slots_ && !scOut.lighting_atlas.IsValid()) {
                    DiscardCurrentRecording(cbIdx);
                    requires_recording_rebuild_ = true;
                    PRIMAL_LOG_STREAM(Error, "Render") << "[SurfaceCache] incomplete light recording";
                    return;
                }
                // T1.1 (C2): producer's RG identity — see BuildRenderGraph twin.
                scLightingRG = scOut.lighting_atlas;
                scNodirectRG = scOut.lighting_nodirect_atlas;   // [E0-B]
            }
            if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
                // X2/A3: SC→DDGI trace 注入走统一 Cache View
                ddgi_pass_->SetSurfaceCacheResources(
                    surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_)));
            }
            if (screen_probe_pass_ && screen_probe_pass_->IsInitialized()) {
                // X2/A3: SC 数据走统一 Cache View（atlas_size/cardCount 与旧
                // settings 传值同源，上传逐字节等价）
                const auto scView = surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_));
                // 2026-09-22 排障：scAvail=NO（Vulkan sponza）一次性打印各字段
                {
                    static bool scDbg = false;
                    if (!scDbg) { scDbg = true;
                        PRIMAL_LOG_STREAM(Error, "Render")
                            << "[SC-DIAG] atlas=" << scView.atlas_size
                            << " lighting=" << (scView.lighting_atlas != rhi::handles::INVALID_RESOURCE)
                            << " card_data=" << (scView.card_data != rhi::handles::INVALID_RESOURCE)
                            << " card_lookup=" << (scView.card_lookup != rhi::handles::INVALID_RESOURCE)
                            << " grid_offsets=" << (scView.grid_offsets != rhi::handles::INVALID_RESOURCE)
                            << " grid_cards=" << (scView.grid_cards != rhi::handles::INVALID_RESOURCE)
                            << " max_cards=" << scView.max_card_count
                            << " card_count=" << scView.card_count << std::endl; }
                }
                screen_probe_pass_->SetSurfaceCacheData(scView);
            // Opt-in validated first-surface owner qualification. SC owner IDs
            // are exactly snapshot order; ambiguous proxy contracts stay unknown.
            std::vector<math::u32v4> zeroOwners;
            if (scene_snapshot_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan &&
                screen_probe_pass_->GetParams().near_field_mode != 0) {
                zeroOwners = ScreenProbeOwners(scene_snapshot_->ActiveInstances(), GetCurrentScene()->GetProxies(),
                                               u32(frameCount_), screen_probe_pass_->GetParams().require_measured_transport);
            }
            if (ddgi_pass_ && ddgi_pass_->UsesMeasuredVisibility())
                surface_cache_pass_->PrepareGeometryConsumer(static_cast<u32>(frameCount_));
            screen_probe_pass_->SetFirstSurfaceInputs(surface_cache_pass_.get(),std::move(zeroOwners),
                nanite::GPUDrivenDrawPipeline::Get().GetMaterialDataBuffer());
            }
        }

        // --- DDGI ---
        lumen::LumenDDGIOutput ddgiOut;
        if (!lmMutex && ddgi_pass_ && ddgi_pass_->IsInitialized()) {
            lumen::DDGICameraData camData{};
            camData.camera_position = camera_position_;
            camData.view_matrix = view_matrix_;
            camData.proj_matrix = proj_matrix_;
            camData.prev_view_matrix = prev_view_matrix_;   // A10: true previous-frame VP
            camData.prev_proj_matrix = prev_proj_matrix_;
            FillDDGISunLight(camData, settings_, world_lights_enabled_);
            camData.frame_index = static_cast<u32>(frameCount_);
            camData.gi_frame_index = giFrameT;
            camData.gi_content_ready = gi_content_ready_frame_!=0xFFFFFFFFu;
            camData.delta_time = settings_.advanced.delta_time_override;
            RGResourceHandle prevColor;
            if (deferredOut.deferred_output_tex != handles::INVALID_RESOURCE)
                prevColor = graph.ImportResource("PrevFrameColor", deferredOut.deferred_output_tex);
            // B11/Phase 2.3: 回灌 pre-gain GI 缓冲（FusionIndirect 输出）——
            // 融合增益与直射不再进探针回路（直射供给由 SC 卡片负责）。
            // Phase 2a: 默认断边（twin 站点与主路径同步，见上方注释）。
            if (RGResourceHandle fused = MakeProbeRadianceSource(graph, cbIdx); fused.IsValid()) {
                prevColor = fused;
                camData.radiance_is_previous_frame = true;
            }
            if (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                device_->GetPlatform() == rhi::RHIPlatform::D3D12) {
                camData.screen_depth = graph.ImportResource("DDGI_CurrentScreenDepth", gpuDraw.GetGBufferDepthSampleable());
                if (camData.radiance_is_previous_frame) {
                    if (depth_history_ && !camera_cut_this_frame_) {
                        const auto previous = depth_history_->GetPreviousFrameDepth(static_cast<u32>(frameCount_));
                        if (previous.is_valid && previous.texture != handles::INVALID_RESOURCE)
                            camData.radiance_depth = graph.ImportResource("DDGI_RadianceDepth", previous.texture);
                    }
                }
                // 断边默认态：radiance_depth 保持无效 = 屏域 radiance 档关断。
            }
            if (surface_cache_pass_ && ddgi_pass_->UsesMeasuredVisibility()) {
            const u32 slot=static_cast<u32>(frameCount_)%3u;
            surface_cache_pass_->PrepareGeometryConsumer(slot);
            for (u32 vi = 0; vi < ddgi_volume_count_; ++vi) {
                if (ddgi_volumes_[vi])
                    ddgi_volumes_[vi]->SetMeasuredGeometrySource(*surface_cache_pass_, static_cast<u32>(frameCount_));
            }
        }
        if(VarianceFenceRequested(device_)) {
            const auto varianceWitness=surface_cache_pass_?surface_cache_pass_->GetGeometryWitnessView(cbIdx):lumen::SurfaceCachePass::GeometryWitnessView{};
            for(auto& volume:ddgi_volumes_)if(volume){volume->SetVarianceFenceSceneProvider(surface_cache_pass_.get());volume->SyncVarianceFenceScene(varianceWitness.scene_epoch,varianceWitness.source_digest);}
        }
        ddgiOut = ddgi_pass_->AddPass(graph, prevColor, camData, static_cast<u32>(frameCount_), scLightingRG);

            // T5.5: secondary volumes (no SC atlas — near-field data only).
            if (NeedsFarProbeUpdates()) {
                for (u32 vi = 1; vi < ddgi_volume_count_; ++vi) {
                    if (ddgi_volumes_[vi] && ddgi_volumes_[vi]->IsInitialized()) {
                        ddgi_volumes_[vi]->AddPass(graph, prevColor, camData,
                                                   static_cast<u32>(frameCount_), RGResourceHandle{});
                    }
                }
            }
        }

        // --- [WRC] twin 站点同步（Step 6.7 的 RWCB 路径镜像，独立接线 block）。
        if (!lmMutex && wrc_volume_count_ > 0 && NeedsWorldRadianceCache()) {
            for (u32 vi = 0; vi < wrc_volume_count_; ++vi) {
                if (!wrc_volumes_[vi] || !wrc_volumes_[vi]->IsInitialized()) continue;
                if (vi == 0 && surface_cache_pass_) {
                    // SC 首帧完成前强制绑 dummy 2D（同 Step 6.7 门控）。
                    if (frameCount_ >= 1) {
                        wrc_volumes_[vi]->SetSurfaceCacheResources(
                            surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_)));
                    } else {
                        wrc_volumes_[vi]->ClearSurfaceCacheResources();
                    }
                }
                lumen::WRCCameraData wrcCam{};
                wrcCam.light_direction = rhi::math::Normalize(settings_.lighting.light_direction);
                wrcCam.light_color = {settings_.lighting.ddgi_light_color.x,
                                      settings_.lighting.ddgi_light_color.y,
                                      settings_.lighting.ddgi_light_color.z};
                wrcCam.sky_color = worldLights.procedural_sky_scale;
                wrcCam.frame_index = static_cast<u32>(frameCount_);
                const RGResourceHandle scRG = (vi == 0) ? scLightingRG : RGResourceHandle{};
                wrc_volumes_[vi]->BeginProbeReadbacks(cbIdx);
                wrc_volumes_[vi]->AddPass(graph, wrcCam, static_cast<u32>(frameCount_), scRG);
            }
        }

        // --- SC-DDGI Integration ---
        // X3/A6 轴4: propagate_sc_to_ddgi=false 跳过喂食边（同 Step 7 路径）
        if (!lmMutex && settings_.lumen.axes.propagate_sc_to_ddgi && NeedsGlossyProbeIrradiance() &&
            scLightingRG.IsValid() && sc_ddgi_module_ && surface_cache_pass_ && ddgi_pass_) {
            SCDDGIInputs scDDGIIn;
            scDDGIIn.ddgi_pass = ddgi_pass_.get();
            scDDGIIn.surface_cache_pass = surface_cache_pass_.get();
            scDDGIIn.frame_index = static_cast<u32>(frameCount_);
            scDDGIIn.current_buffer_index = cbIdx;
            scDDGIIn.sc_lighting_rg = scLightingRG;
            scDDGIIn.ddgi_irradiance = ddgiOut.ddgi_irradiance;
            scDDGIIn.ddgi_irradiance_hist = ddgiOut.ddgi_irradiance_hist;
            sc_ddgi_module_->AddPass(graph, scDDGIIn);
        }

        // --- GIGather ---
        GIGatherOutputs giOut;
        if (!lmMutex && gi_gather_module_ && ddgi_pass_ && ddgi_pass_->IsInitialized() && lumen::GIDebug().gi_gather) {
            auto gbufferDepthGI = graph.ImportResource("GBufferDepthGI", gpuDraw.GetGBufferDepthSampleable());
            auto gbufferNormalGI = graph.ImportResource("GBufferNormalGI", gpuDraw.GetGBufferNormal());
            auto gbufferOrmGI = graph.ImportResource("GBufferOrmGI", gpuDraw.GetGBufferORM());
            GIGatherInputs giIn;
            if (deferred_samples_ != handles::INVALID_RESOURCE && std::getenv("PRIMAL_F350_GI_BINDINGS")) {
                giIn.probe_sample_staging = deferred_samples_;
                giIn.probe_sample_offset = ddgiSampleOffset;
                giIn.probe_sample_mask = &ddgi_sample_mask_;
            }
            ConfigureGatherVolumes(giIn);
            giIn.static_probe_volume = static_probe_volume_.get();
            giIn.gbuffer_depth = gpuDraw.GetGBufferDepthSampleable();
            giIn.gbuffer_normal = gpuDraw.GetGBufferNormal();
            giIn.gbuffer_orm = gpuDraw.GetGBufferORM();
            giIn.gbuffer_depth_rg = gbufferDepthGI;
            giIn.gbuffer_normal_rg = gbufferNormalGI;
            giIn.gbuffer_orm_rg = gbufferOrmGI;
            giIn.view_matrix = view_matrix_;
            giIn.proj_matrix = proj_matrix_;
            giIn.current_buffer_index = cbIdx;
            giIn.frame_index = static_cast<u32>(frameCount_);
            giIn.fallback_texture = black_texture_;
            ConfigureGatherGeometry(giIn,cbIdx);
        giOut = gi_gather_module_->AddPasses(graph, giIn);
        }

        // --- SSGI (Screen Space GI) ---
        lumen::LumenSSGIOutput ssgiOut;
        // T8.13: SSGI/SPGI are alternative screen-space GI solutions — running
    // both costs 31ms GPU (18.3+12.6, 85% of frame) with overlapping
    // contribution (T8.7 A/B: SSGI ≈ 0 where SPGI exists). Policy: SPGI
    // active ⇒ SSGI passes skipped; SSGI_FORCE=1 keeps both for A/B.
    const bool spgiActive = screen_probe_pass_ && screen_probe_pass_->IsInitialized();
    const bool ssgiSuppressed = (spgiActive || world_bounce_reference_.ReusesStaticInputs()) && !std::getenv("SSGI_FORCE");
    if (!lmMutex && ssgi_pass_ && ssgi_pass_->ReadyFor(render_width_, render_height_) && hzb_system_ && !ssgiSuppressed) {
            auto gbufferNormalSSGI = graph.ImportResource("GBufferNormal_SSGI", gpuDraw.GetGBufferNormal());
            auto gbufferDepthSSGI = graph.ImportResource("GBufferDepth_SSGI", gpuDraw.GetGBufferDepthSampleable());
            auto gbufferVelocitySSGI = graph.ImportResource("GBufferVelocity_SSGI", gpuDraw.GetGBufferVelocity());
            auto hzbHandle = graph.ImportResource("HZBTexture_SSGI", hzb_system_->GetHZBTexture());

            RGResourceHandle prevColorSSGI;
            if (deferredOut.deferred_output_tex != handles::INVALID_RESOURCE)
                prevColorSSGI = graph.ImportResource("PrevFrameColor_SSGI", deferredOut.deferred_output_tex);

            lumen::SSGICameraData ssgiCam{};
            ssgiCam.view_matrix = view_matrix_;
            ssgiCam.proj_matrix = proj_matrix_;
            ssgiCam.prev_view_matrix = prev_view_matrix_;   // A10: true previous-frame VP
            ssgiCam.prev_proj_matrix = prev_proj_matrix_;
            ssgiCam.frame_index = static_cast<u32>(frameCount_);
            ssgiCam.delta_time = settings_.advanced.delta_time_override;
            ssgiCam.camera_cut = camera_cut_this_frame_;
            PrepareSSGIReprojection(*ssgi_pass_, gpuDraw, depth_history_.get(), ssgiCam);

            ssgiOut = ssgi_pass_->AddPass(graph, gbufferNormalSSGI, gbufferDepthSSGI,
                gbufferVelocitySSGI, hzbHandle, prevColorSSGI,
                ssgiCam, static_cast<u32>(frameCount_),
                hzb_system_->GetMipLevels());
        }

        // --- SPGI (Screen Probe GI) ---
        lumen::ScreenProbeGIOutput spgiOut;
        const bool currentLighting = UseCurrentProbeLighting(scLightingRG, deferredOut.deferred_output_rg,
                                                             ddgiOut.ddgi_irradiance);
        if (!lmMutex && screen_probe_pass_ && screen_probe_pass_->IsInitialized() &&
            (frameCount_ > 0 || currentLighting) &&
            (!world_bounce_reference_.ReusesStaticInputs() || neural_capture_module_ || neural_denoise_module_ || neural_nr_module_)) {
            // T2.2: DDGI probe fallback for miss rays
            if (ddgi_pass_ && ddgi_pass_->IsInitialized()) {
                if (settings_.lumen.axes.fallback_spgi_to_ddgi) {
                    const auto slots = lumen::DDGISlotsForFrame(static_cast<u32>(frameCount_));
                    screen_probe_pass_->SetDDGIFallbackData(ddgi_pass_->GetVolumeViewBySlot(
                        currentLighting ? slots.currentIndex : slots.previousIndex));
                } else {
                    // X3/A6 轴4: fallback 边关断 → Clear 语义（空 view 置
                    // ddgi_fallback_available_=false，miss 回落天空常量）
                    screen_probe_pass_->SetDDGIFallbackData(lumen::DDGIVolumeView{});
                }
            }
            // [WRC] A3 twin 站点同步（fallback_spgi_to_wrc 边，见 Step 9 注释）。
            {
                bool wrcEdge = settings_.lumen.wrc_spgi_consume &&
                               wrc_volume_count_ > 0 &&
                               wrc_volumes_[0] && wrc_volumes_[0]->IsInitialized();
                if (wrcEdge) {
                    screen_probe_pass_->SetWRCCacheData(
                        wrc_volumes_[0]->GetCacheView(static_cast<u32>(frameCount_)),
                        wrc_volumes_[0]->GetConsumeCounterBuffer(), true);
                } else {
                    screen_probe_pass_->SetWRCCacheData(lumen::WRCCacheView{},
                                                        rhi::handles::INVALID_RESOURCE, false);
                }
            }
            auto spDepth = graph.ImportResource("GBufferDepth_SP", gpuDraw.GetGBufferDepthSampleable());
            auto spNormal = graph.ImportResource("GBufferNormal_SP", gpuDraw.GetGBufferNormal());

            RGResourceHandle spRadiance = deferredOut.deferred_output_rg.IsValid()
                ? deferredOut.deferred_output_rg
                : screen_probe_pass_->GetParams().require_measured_transport ? RGResourceHandle{}
                : graph.ImportResource("SPBlackFallback", black_texture_);

            lumen::ScreenProbeCameraData spCam{};
            if (screen_probe_pass_->GetParams().require_measured_transport)
                spCam.raster_jitter = [&gpuDraw](u32 frame, math::v2& j) { return gpuDraw.GetLastRasterJitterNDC(frame, j); };
            spCam.view_matrix = view_matrix_;
            spCam.proj_matrix = proj_matrix_;
            spCam.prev_view_matrix = prev_view_matrix_;
            spCam.prev_proj_matrix = prev_proj_matrix_;
            if (camera_cut_this_frame_ && screen_probe_pass_) {
                screen_probe_pass_->RequestTemporalReset();   // A11
            }
            // T1.1 (C2): single RG identity for the SC lighting atlas
            if (screen_probe_pass_ && scLightingRG.IsValid()) {
                screen_probe_pass_->SetExternalLightingRG(scLightingRG);
                screen_probe_pass_->SetExternalNoDirectLightingRG(scNodirectRG);   // [E0-B]
            }
            spCam.camera_position = camera_position_;
            spCam.frame_index = static_cast<u32>(frameCount_);

            // T5.1: HZB near-field input for the hybrid split trace.
            RGResourceHandle spHzb;
            if (hzb_system_) {
                spHzb = graph.ImportResource("HZBTexture_SPGI", hzb_system_->GetHZBTexture());
                screen_probe_pass_->SetHZBData(hzb_system_->GetHZBTexture(),
                                               hzb_system_->GetMipLevels());
            }
            spgiOut = screen_probe_pass_->AddPass(graph, spDepth, spNormal,
                spRadiance, spCam, static_cast<u32>(frameCount_), spHzb,
                currentLighting ? ddgiOut.ddgi_irradiance : RGResourceHandle{});

            // M1 采集（第二渲染路径，同上）。
            if (neural_capture_module_ && neural_capture_module_->IsInitialized()) {
                NeuralCaptureInputs capIn;
                capIn.spgi_gi_output = spgiOut.gi_output;
                capIn.gbuffer_depth = spDepth;
                capIn.gbuffer_normal = spNormal;
                capIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
                capIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
                capIn.current_buffer_index = cbIdx;
                capIn.camera_cut = camera_cut_this_frame_;
                capIn.source_frame = frameCount_;
                neural_capture_module_->AddPass(graph, capIn);
            }
 
            // M1 神经降噪推理（第二渲染路径，同上）。
            if (neural_denoise_module_ && neural_denoise_module_->IsInitialized()) {
                NeuralDenoiseInputs dnIn;
                dnIn.spgi_gi_output = spgiOut.gi_output;
                dnIn.gbuffer_depth = spDepth;
                dnIn.gbuffer_normal = spNormal;
                dnIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
                dnIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
                dnIn.current_buffer_index = cbIdx;
                neural_denoise_module_->AddPass(graph, dnIn);
            }
            // NR transformer 推理（第二渲染路径，同上）。
            if (neural_nr_module_ && neural_nr_module_->IsInitialized()) {
                NeuralNRInputs nrIn;
                nrIn.spgi_gi_output = spgiOut.gi_output;
                nrIn.gbuffer_depth = spDepth;
                nrIn.gbuffer_normal = spNormal;
                nrIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
                nrIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
                nrIn.current_buffer_index = cbIdx;
                nrIn.camera_cut = camera_cut_this_frame_;
                neural_nr_module_->AddPass(graph, nrIn);
            }
        }

        // --- Volume (Froxel Fog or Ray March) ---
        volume::VolumeOutput volumeOut;
        if (!lmMutex && froxel_fog_pass_ && froxel_fog_pass_->IsInitialized()) {
            volume::FroxelInputs froxelIn;
            if (screen_probe_pass_ && !camera_cut_this_frame_)
                froxelIn.spgi_ambient_tex = screen_probe_pass_->GetFilteredOutputTexture();
            froxelIn.gbuffer_depth = graph.ImportResource("GBufferDepth_Volume", gpuDraw.GetGBufferDepthSampleable());
            froxelIn.scene_color = deferredOut.deferred_output_rg;
            froxelIn.shadow_map = shadowOut.shadow_visibility_rg;
            froxelIn.shadow_matrix0 = shadowOut.shadow_matrix[0];
            froxelIn.shadow_matrix1 = shadowOut.shadow_matrix[1];
            // P2-B（sponza-gap-audit §4.6）: 雾的阴影输入换成 light-space VSM
            // moments + 全 4 级联矩阵。屏幕空间表面可见性图不再被雾采样（屏幕 UV
            // 与 light VP UV 不对应，表面可见性不描述空间点遮挡）。
            // P1（sponza-gap-reaudit §4.4）: 同时传入 PCSS 深度图；无 moments
            // （默认 PCSS）时 FroxelFogPass 自动切换 shadow_mode=2 深度比较，
            // 不再恒 lit。级联数按 4 传入，模式由纹理有效性在 pass 内决定。
            if (froxel_shadows_enabled_) {
                for (u32 c = 0; c < 4; ++c) {
                    froxelIn.shadow_moments[c] = shadowOut.shadow_moments_rg[c];
                    froxelIn.shadow_matrices[c] = shadowOut.shadow_matrix[c];
                    froxelIn.shadow_depth[c] = shadowOut.shadow_depth_rg[c];
                }
                froxelIn.shadow_cascade_count = 4u;
            }

            auto& globalSDF = nanite::GlobalSDF::Get();
            if (globalSDF.IsInitialized()) {
                for (u32 c = 0; c < std::min(3u, globalSDF.GetConfig().cascade_count); ++c) {
                    const auto& cascade = globalSDF.GetCascade(c);
                    if (cascade.sdf_texture != handles::INVALID_RESOURCE) {
                        std::string name = "SDFCascade" + std::to_string(c) + "_Volume";
                        auto sdfRG = graph.ImportResource(name, cascade.sdf_texture);
                        if (c == 0) froxelIn.sdf_cascade_0 = sdfRG;
                        else if (c == 1) froxelIn.sdf_cascade_1 = sdfRG;
                        else if (c == 2) froxelIn.sdf_cascade_2 = sdfRG;
                    }
                }
            }

            volume::VolumeCameraData volCam{};
            volCam.camera_position = camera_position_;
            volCam.view_matrix = view_matrix_;
            volCam.proj_matrix = proj_matrix_;
            math::v3 lightDir = Normalize(settings_.lighting.light_direction);
            volCam.light_direction = lightDir;
            volCam.light_color = {settings_.lighting.light_color.x, settings_.lighting.light_color.y, settings_.lighting.light_color.z};
            volCam.frame_index = static_cast<u32>(frameCount_);
            froxelIn.camera_data = volCam;
            froxelIn.width = render_width_;
            froxelIn.height = render_height_;

            auto froxelOut = froxel_fog_pass_->AddPass(graph, froxelIn);
            volumeOut.volume_scatter = froxelOut.volume_scatter;
            volumeOut.valid = froxelOut.valid;
        } else if (!lmMutex && volume_pass_ && volume_pass_->IsInitialized()) {
            volume::VolumeInputs volIn;
            volIn.gbuffer_depth = graph.ImportResource("GBufferDepth_Volume", gpuDraw.GetGBufferDepthSampleable());
            volIn.scene_color = deferredOut.deferred_output_rg;
            volIn.shadow_map = shadowOut.shadow_visibility_rg;

            auto& globalSDF = nanite::GlobalSDF::Get();
            if (globalSDF.IsInitialized()) {
                for (u32 c = 0; c < std::min(3u, globalSDF.GetConfig().cascade_count); ++c) {
                    const auto& cascade = globalSDF.GetCascade(c);
                    if (cascade.sdf_texture != handles::INVALID_RESOURCE) {
                        std::string name = "SDFCascade" + std::to_string(c) + "_Volume";
                        auto sdfRG = graph.ImportResource(name, cascade.sdf_texture);
                        if (c == 0) volIn.sdf_cascade_0 = sdfRG;
                        else if (c == 1) volIn.sdf_cascade_1 = sdfRG;
                        else if (c == 2) volIn.sdf_cascade_2 = sdfRG;
                    }
                }
            }

            volume::VolumeCameraData volCam{};
            volCam.camera_position = camera_position_;
            volCam.view_matrix = view_matrix_;
            volCam.proj_matrix = proj_matrix_;
            math::v3 lightDir = Normalize(settings_.lighting.light_direction);
            volCam.light_direction = lightDir;
            volCam.light_color = {settings_.lighting.light_color.x, settings_.lighting.light_color.y, settings_.lighting.light_color.z};
            volCam.frame_index = static_cast<u32>(frameCount_);
            volIn.camera_data = volCam;
            volIn.width = render_width_;
            volIn.height = render_height_;
            volumeOut = volume_pass_->AddPass(graph, volIn);
        }

        // --- SSR (Screen-Space Reflections) ---
        // Trace → Temporal → Upsample. Output is a pure reflection-color texture
        // (RGBA16F: RGB=reflection, A=strength). FusionComposite blends it in.
        PostProcess::SSRPassData ssrOutRWCB;
        if (!lmMutex && CanTraceScreenReflections()) {
            RGResourceHandle hdrSSR;
            if (deferredOut.deferred_output_rg.IsValid()) {
                hdrSSR = deferredOut.deferred_output_rg;
            } else if (deferredOut.deferred_output_tex != handles::INVALID_RESOURCE) {
                hdrSSR = graph.ImportResource("SSR_HdrSource", deferredOut.deferred_output_tex);
            }
            auto depthSSR = graph.ImportResource("GBufferDepth_SSR", gpuDraw.GetGBufferDepthSampleable());
            auto hzbSSR   = graph.ImportResource("HZBTexture_SSR", hzb_system_->GetHZBTexture());
            auto velSSR   = graph.ImportResource("GBufferVelocity_SSR", gpuDraw.GetGBufferVelocity());
            auto ormSSR   = graph.ImportResource("GBufferORM_SSR", gpuDraw.GetGBufferORM());

            math::m4x4 invProjRWCB = Inverse(proj_matrix_);
            ssrOutRWCB = PostProcess::AddSSRPass(graph, hdrSSR, depthSSR, hzbSSR, velSSR, ormSSR,
                render_width_, render_height_, static_cast<u32>(frameCount_),
                proj_matrix_, invProjRWCB, settings_.ssr, hzb_system_->GetMipLevels(), camera_cut_this_frame_);
        }

        // --- Fluid Render ---
        fluid::FluidOutput fluidOut;

        // --- Volume Object Rendering (forward, into scatter texture) ---
        // Must run BEFORE graph.Execute() so scatter texture can be imported into FusionComposite.
        rendergraph::RGResourceHandle volume_scatter_rg;
        if (!lmMutex && volume_renderer_ && volume_renderer_->IsInitialized()) {
            volume::VolumeCameraData volCam{};
            volCam.camera_position = camera_position_;
            volCam.view_matrix = view_matrix_;
            volCam.proj_matrix = proj_matrix_;
            math::v3 lightDir = Normalize(settings_.lighting.light_direction);
            volCam.light_direction = lightDir;
            volCam.light_color = {settings_.lighting.light_color.x, settings_.lighting.light_color.y, settings_.lighting.light_color.z};
            volCam.frame_index = static_cast<u32>(frameCount_);

            volume_renderer_->Render(cmd,
                volCam,
                static_cast<u32>(frameCount_),
                render_width_,
                render_height_);

            volume_scatter_rg = graph.ImportResource("VolumeScatter",
                volume_renderer_->GetScatterTexture(static_cast<u32>(frameCount_)));
        }

        // --- FusionComposite ---
        // Lightmap UV pre-pass（v3：UpdateFrame 已提前到 deferred 后的互斥
        // 判定；见 BuildRenderGraph 站点同注释）。
        if (lightmap_module_) {
            LightmapModule::FrameInputs lmFrame;
            lmFrame.frame_index = static_cast<u32>(frameCount_);
            lmFrame.render_width = render_width_;
            lmFrame.render_height = render_height_;
            lmFrame.view_projection = LightmapUvPassViewProjection(proj_matrix_, view_matrix_);
            lmFrame.gbuffer_depth_rg =
                graph.ImportResource("GBufferDepth_LM", gpuDraw.GetGBufferDepthSampleable());
            lmFrame.encoder_flush = lmMutex;
            lightmap_module_->AddUVPrePass(graph, lmFrame);
        }

        FusionOutputs fusionOut;
        // [2026-11-02 合并轮] lmMutex 语义收窄（twin 站点同步，见上站注）：
        // 只禁 diffuse GI fusion，environment-specular 通道放行。
        const bool fuseGI = !lmMutex &&
            (settings_.quality.enable_ssgi || settings_.quality.enable_ssr ||
             settings_.quality.enable_screen_probes) && lumen::GIDebug().fusion;
        if (fusion_module_ && (fuseGI || deferredOut.environment_specular_rg.IsValid() || volumeOut.valid)) {
            const auto environmentVisibility=AddEnvironmentVisibility(graph,gpuDraw,cbIdx,gbufferDepthRG,gbufferNormalRG,gbufferOrmRG);
            FusionInputs fusionIn;
            fusionIn.environment_visibility_required=EnvironmentVisibilityRequested(device_);
            fusionIn.environment_visibility_rg=environmentVisibility.visibility_rg;
            fusionIn.environment_visibility_tex=environmentVisibility.visibility_tex;
            fusionIn.environment_specular_rg = deferredOut.environment_specular_rg;
            fusionIn.environment_specular_tex = deferredOut.environment_specular_tex;
            fusionIn.environment_only = !fuseGI;
            if (!editor_mode_ && fuseGI) fusionIn.required_diffuse = play_diffuse_;
            fusionIn.primary_input_rg = deferredOut.deferred_output_rg;
            fusionIn.primary_input_tex = deferredOut.deferred_output_tex;
            // TEMP diagnosis: SSGI_SILENCE=1 mutes SSGI into fusion (black)
            // while keeping the fusion path itself alive — isolates the SSGI
            // prevColor feedback loop without disabling fusion.
            // 伪影1（楔形加性亮斑）二分：SSAO_SILENCE / DDGI_SILENCE /
            // SPGI_SILENCE 逐项静音（与 SSGI_SILENCE 同模式）。
            fusionIn.ssgi_rg = std::getenv("SSGI_SILENCE")
                ? rendergraph::RGResourceHandle{} : ssgiOut.ssgi_output;
            fusionIn.ssgi_tex = handles::INVALID_RESOURCE;
            fusionIn.ddgi_rg = std::getenv("DDGI_SILENCE")
                ? rendergraph::RGResourceHandle{} : giOut.gi_output_rg;
            // 注意：ddgi_tex 承载真实物理句柄（与 ssgi 不同，DDGI 的 tex/rg
            // 双路径都是活的）——曾误置 INVALID 掐断 DDGI 纹理路径，GI 退化
            // 为解析 sky fallback（2026-09-02 回归，同日修复）。
            fusionIn.ddgi_tex = std::getenv("DDGI_SILENCE")
                ? handles::INVALID_RESOURCE : giOut.gi_output_tex;
            fusionIn.ddgi_specular_rg = std::getenv("DDGI_SILENCE")
                ? rendergraph::RGResourceHandle{} : giOut.gi_specular_rg;
            fusionIn.ddgi_specular_tex = std::getenv("DDGI_SILENCE")
                ? handles::INVALID_RESOURCE : giOut.gi_specular_tex;
            fusionIn.spgi_rg = std::getenv("SPGI_SILENCE")
                ? rendergraph::RGResourceHandle{} : spgiOut.gi_output;
            fusionIn.spgi_tex = handles::INVALID_RESOURCE;
            fusionIn.spgi_pass = screen_probe_pass_.get();
            fusionIn.gbuffer_albedo = gpuDraw.GetGBufferAlbedo();
            fusionIn.ssao_rg = std::getenv("SSAO_SILENCE")
                ? rendergraph::RGResourceHandle{} : ssaoOut.ssao_output;
            fusionIn.ssao_tex = ssao_pass_ && NeedsScreenSpaceAO() ? ssao_pass_->GetFilterTexture() : black_texture_;
            if (!editor_mode_ && fuseGI && lumen::UseDepthUpsample(device_->GetPlatform(), settings_.lumen))
                fusionIn.receiver_depth = gpuDraw.GetGBufferDepthSampleable();
            fusionIn.ssr_rg = ssrOutRWCB.outputColor;
            fusionIn.ssr_tex = handles::INVALID_RESOURCE;
            fusionIn.gbuffer_orm = gpuDraw.GetGBufferORM();
            // sun-audit P1: GI_LADDER_DUMP 能量台账输入（vis 半分辨率 R8 + invVP）
            fusionIn.shadow_vis_tex = shadowOut.shadow_visibility_tex;
            fusionIn.inv_view_projection = Inverse(proj_matrix_ * view_matrix_);
            fusionIn.current_buffer_index = cbIdx;
            // Phase 1d: twin 站点同步——frame_index 是三缓冲槽位单一事实源
            // （漏设会钉死 slot0/prevIdx=2，仪表与下游读到未写槽 = NaN）。
            fusionIn.frame_index = static_cast<u32>(frameCount_);
            fusionIn.render_width = render_width_;
            fusionIn.render_height = render_height_;
            fusionIn.black_texture = black_texture_;
            fusionIn.volume_scatter_rg = volume_scatter_rg.IsValid()
                ? volume_scatter_rg : volumeOut.volume_scatter;
            // WRC 计划 Stream C1（Fusion 档位化）twin 站点同步（见 2790 处注释）。
            fusionIn.pixel_gi_spgi_only = settings_.lumen.axes.use_screen_probes;

            // [REFL R4/R5] twin 站点同步：SSR composite 之后、fusion 之前。
            if (!fusionIn.environment_only && refl_specular_pass_ && refl_specular_pass_->IsInitialized()) {
                lumen::ReflSpecularTracePass::FrameData reflIn{};
                reflIn.depth_rg = gbufferDepthDL;
                reflIn.depth = gpuDraw.GetGBufferDepthSampleable();
                reflIn.albedo = gpuDraw.GetGBufferAlbedo();
                reflIn.orm = gpuDraw.GetGBufferORM();
                reflIn.ssr_rg = ssrOutRWCB.outputColor;
                reflIn.normal = gpuDraw.GetGBufferNormal();
                reflIn.inv_view_proj = Inverse(proj_matrix_ * view_matrix_);
                reflIn.camera_pos = camera_position_;
                reflIn.width = render_width_;
                reflIn.height = render_height_;
                if (surface_cache_pass_ && surface_cache_pass_->IsInitialized()) {
                    reflIn.sc = surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_));
                }
                if (wrc_volume_count_ > 0 && wrc_volumes_[0] && wrc_volumes_[0]->IsInitialized()) {
                    reflIn.wrc = wrc_volumes_[0]->GetCacheView(static_cast<u32>(frameCount_));
                    reflIn.ray_max_distance = wrc_volumes_[0]->GetParams().ray_max_distance;
                }
                if (offline_sdf_texture_ != handles::INVALID_RESOURCE && offline_sdf_resolution_ > 0) {
                    reflIn.offline_sdf = offline_sdf_texture_;
                    reflIn.offline_sdf_origin = offline_sdf_origin_;
                    reflIn.offline_sdf_extent = offline_sdf_extent_;
                    reflIn.offline_sdf_resolution = offline_sdf_resolution_;
                    reflIn.signed_sdf = offline_sdf_signed_;
                }
                reflIn.sky_color = worldLights.procedural_sky_scale;
                reflIn.sky_tier = lumen::WRCSkyTier();
                reflIn.probe_mode = ReflProbeEnabled();
                fusionIn.refl_specular_rg = refl_specular_pass_->AddPass(
                    graph, reflIn, static_cast<u32>(frameCount_));
                fusionIn.refl_specular_tex = refl_specular_pass_->GetOutputTex(
                    static_cast<u32>(frameCount_));
            }

            sampleAttachments(true);
            if (world_bounce_reference_.IsEnabled() && surface_cache_pass_)
                world_bounce_reference_.AddPass(graph,fusionIn,worldLights,surface_cache_pass_->GetCacheView(frameCount_),
                    surface_cache_pass_->GetNormalAtlas(),gpuDraw.GetGBufferDepthSampleable(),gpuDraw.GetGBufferNormal(),
                    gbufferDepthDL,gbufferNormalDL,scLightingRG,[&gpuDraw,frame=static_cast<u32>(frameCount_)](math::v2& jitter) {
                        return gpuDraw.GetLastRasterJitterNDC(frame,jitter);
                    });
            if (strict_debug_capture_ && debug_view_ == static_cast<u32>(PassDebugView::GIIndirect))
                fusionIn.indirect_draw_recorded = &indirect_drawn_;
            fusionOut = fusion_module_->AddPasses(graph, fusionIn);
            if (deferred_samples_ != handles::INVALID_RESOURCE && std::getenv("PRIMAL_F350_GI_BINDINGS")) {
                struct GISamples { RGResourceHandle textures[5]; };
                const GISamples sources{{fusionIn.ddgi_rg, fusionIn.spgi_rg, fusionIn.ssgi_rg,
                                         fusionOut.indirect_rg, fusionOut.output_rg}};
                graph.AddPass<GISamples>("FusionSourcesSamples", RGPassType::Copy, RGPassCategory::Copy,
                    [sources](GISamples& d, RenderGraphBuilder& b) {
                        b.SideEffect();
                        for (u32 i = 0; i < std::size(d.textures); ++i)
                            if (sources.textures[i].IsValid())
                                d.textures[i] = b.Read(sources.textures[i], ResourceState::CopySource);
                    },
                    [this](const GISamples& d, RenderGraphContext& ctx) {
                        for (u32 src = 0; src < std::size(d.textures); ++src) {
                            if (!d.textures[src].IsValid()) continue;
                            auto* res = ctx.graph->GetResource(d.textures[src]);
                            if (!res) continue;
                            const auto tex = res->GetPhysicalHandle();
                            u32 w = 0, h = 0;
                            if (!device_->GetTextureSize(tex, w, h) || !w || !h ||
                                device_->GetTextureFormat(tex) != DataFormat::RGBA16_Float) continue;
                            BufferTextureCopyRegion regions[samplesPerMrt]{};
                            for (u32 i = 0; i < samplesPerMrt; ++i) {
                                auto& region = regions[i];
                                region.bufferOffset = sampleStride * (giSampleOffset + src * samplesPerMrt + i);
                                region.imageSubresource.layerCount = 1;
                                region.imageOffset = {s32(w * deferredPixels[i][0] / 2560),
                                                      s32(h * deferredPixels[i][1] / 1440), 0};
                                region.imageExtent = {1, 1, 1};
                            }
                            ctx.cmdBuffer->CopyTextureToBuffer(tex, deferred_samples_, regions, samplesPerMrt);
                            gi_sample_mask_ |= 1u << src;
                            PRIMAL_LOG_STREAM(Info, "Render") << "[F350GISource] src=" << giSampleNames[src]
                                << " tex=" << tex << " size=" << w << "x" << h;
                        }
                        auto* probes = screen_probe_pass_.get();
                        if (probes && d.textures[1].IsValid() && !probes->Tier3Enabled()) {
                            const auto view = probes->GetCompletedProbeView(frameCount_);
                            const ResourceHandle buffers[] = {view.positions, view.normals, probes->GetHitDistanceBuffer(),
                                probes->GetRayRadianceBuffer(frameCount_), view.filtered_sh};
                            static_assert(std::size(buffers) == std::size(probeSampleNames));
                            const u32 gridW = probes->GetGridWidth(), gridH = probes->GetGridHeight();
                            const u64 slots = u64(gridW) * gridH;
                            ctx.cmdBuffer->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                                                        AccessFlag::ShaderWrite, AccessFlag::TransferRead);
                            for (u32 src = 0; src < std::size(buffers); ++src) {
                                u64 bytes = 0;
                                if (!slots || slots != probes->SlotCount() || !device_->GetBufferByteSize(buffers[src], bytes) ||
                                    bytes % slots || bytes / slots < sizeof(math::v4)) continue;
                                const u64 stride = bytes / slots;
                                for (u32 i = 0; i < samplesPerMrt; ++i) {
                                    const u32 x = gridW * deferredPixels[i][0] / 2560, y = gridH * deferredPixels[i][1] / 1440;
                                    const u64 dest = sampleStride * probeSampleOffset + sizeof(math::v4) * (src * samplesPerMrt + i);
                                    ctx.cmdBuffer->CopyBuffer(buffers[src], deferred_samples_, stride * (u64(y) * gridW + x), dest, sizeof(math::v4));
                                }
                                probe_sample_mask_ |= 1u << src;
                                PRIMAL_LOG_STREAM(Info, "Render") << "[F350ProbeBuffer] slot=" << frameCount_ % 3
                                    << " source=" << probeSampleNames[src] << " handle=" << buffers[src] << " bytes_per_tile=" << stride;
                            }
                        }
                        ctx.cmdBuffer->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                            AccessFlag::TransferWrite, AccessFlag::HostRead);
                    });
            }
        }

        // Lightmap 独立消费级（twin 站点同步，见 BuildRenderGraph 同名块：
        // 默认互斥（deferred 直射为底图）；COEXIST=1 时消费 fusion 输出；
        // v3 架构轮 = 间接辐照度叠加，albedo = GBuffer 反照率调制）。
        RGResourceHandle lightmapOutRG;
        if (lightmap_module_) {
            LightmapModule::FrameInputs lmComp;
            lmComp.frame_index = static_cast<u32>(frameCount_);
            lmComp.render_width = render_width_;
            lmComp.render_height = render_height_;
            lmComp.gbuffer_albedo_tex = gpuDraw.GetGBufferAlbedo();
            lmComp.gbuffer_albedo_rg = gbufferAlbedoRG.IsValid()
                ? gbufferAlbedoRG
                : graph.ImportResource("GBufferAlbedo_LM", gpuDraw.GetGBufferAlbedo());
            if (lmMutex) {
                lmComp.scene_color_tex = deferredOut.deferred_output_tex;
                lightmapOutRG = lightmap_module_->AddCompositePass(graph, lmComp,
                                                                   deferredOut.deferred_output_rg);
            } else if (fusionOut.output_tex != rhi::handles::INVALID_RESOURCE) {
                lmComp.scene_color_tex = fusionOut.output_tex;
                lightmapOutRG = lightmap_module_->AddCompositePass(graph, lmComp,
                                                                   fusionOut.output_rg);
            }
        }

        // --- PostProcess: TAA → Bloom → ToneMapping ---
        // Mirrors BuildRenderGraph Step 10.5. TAA resolves the sub-pixel jitter
        // injected by GPUDrivenDraw during GBuffer recording.
        RGResourceHandle ppInputRG;
        if (lightmapOutRG.IsValid()) {
            ppInputRG = lightmapOutRG;
        } else if (fusionOut.output_tex != handles::INVALID_RESOURCE) {
            ppInputRG = fusionOut.output_rg;
        } else if (deferredOut.deferred_output_rg.IsValid()) {
            ppInputRG = deferredOut.deferred_output_rg;
        }
        if (fluid_render_pass_ && fluid_render_pass_->IsInitialized() && ppInputRG.IsValid()) {
            fluid::FluidInputs fluidIn;
            fluidIn.frame_index = cbIdx;
            fluidIn.view_matrix = view_matrix_;
            fluidIn.proj_matrix = proj_matrix_;
            fluidIn.camera_position = camera_position_;
            fluidIn.scene_color = ppInputRG;
            fluidIn.gbuffer_depth = graph.ImportResource("GBufferDepth_Fluid", gpuDraw.GetGBufferDepthSampleable());
            fluidIn.width = render_width_;
            fluidIn.height = render_height_;
            fluidOut = fluid_render_pass_->AddPass(graph, fluidIn);
            if (fluidOut.valid) ppInputRG = fluidOut.fluid_color;
        }
        // Player uses this RenderWithCommandBuffer path. Keep the ocean draw
        // in the same RenderGraph and command buffer as the fluid sphere and
        // deferred scene so color/depth ordering is identical to Render().
        if (forward_renderer_ &&
            (forward_renderer_->HasOceanMesh() || forward_renderer_->HasLiquidMesh()) &&
            ppInputRG.IsValid()) {
            struct OceanPassDataRWCB {
                RGResourceHandle color;
                RGResourceHandle depth;
                u32 frame_index;
                u32 width;
                u32 height;
                math::m4x4 view;
                math::m4x4 proj;
                math::v3 camera;
                double seconds;
            };
            const RGResourceHandle oceanColor = ppInputRG;
            const RGResourceHandle oceanDepth = graph.ImportResource(
                "OceanSurface_GBufferDepth_RWCB", gpuDraw.GetGBufferDepthSampleable(),
                ResourceState::DepthStencil);
            graph.AddPass<OceanPassDataRWCB>(
                "OceanSurface",
                RGPassType::Graphics,
                RGPassCategory::Lighting,
                [=](OceanPassDataRWCB& data, RenderGraphBuilder& builder) {
                    builder.Read(oceanColor, ResourceState::RenderTarget);
                    builder.Write(oceanColor, ResourceState::RenderTarget);
                    builder.Read(oceanDepth, ResourceState::DepthStencil);
                    data.color = oceanColor;
                    data.depth = oceanDepth;
                    data.frame_index = cbIdx;
                    data.width = render_width_;
                    data.height = render_height_;
                    data.view = view_matrix_;
                    data.proj = proj_matrix_;
                    data.camera = camera_position_;
                    data.seconds = forward_renderer_->OceanSeconds(cbIdx);
                },
                [this](const OceanPassDataRWCB& data, RenderGraphContext& ctx) {
                    if (!ctx.graph || !ctx.cmdBuffer) return;
                    auto* colorResource = ctx.graph->GetResource(data.color);
                    auto* depthResource = ctx.graph->GetResource(data.depth);
                    if (!colorResource || !depthResource) return;
                    forward_renderer_->RenderOceanToTarget(
                        ctx.cmdBuffer, colorResource->GetPhysicalHandle(),
                        depthResource->GetPhysicalHandle(), data.frame_index,
                        data.view, data.proj, data.camera, data.seconds,
                        data.width, data.height);
                });
        }
        // Planar reflection composite — mirrors BuildRenderGraph Step 10.45.
        if (reflection_module_ && reflection_module_->IsEnabled() && ppInputRG.IsValid() &&
            scene_snapshot_) {
            PlanarReflectionInputs reflInRWCB;
            reflInRWCB.scene_snapshot = scene_snapshot_.get();
            reflInRWCB.scene_depth = gbufferDepthRG.IsValid() ? gbufferDepthRG :
                graph.ImportResource("TAA_CanonicalDepth_RWCB", gpuDraw.GetGBufferDepthSampleable());
            reflInRWCB.view_matrix = view_matrix_;
            reflInRWCB.proj_matrix = proj_matrix_;
            reflInRWCB.camera_position = camera_position_;
            math::v3 mLDirRWCB = Normalize(settings_.lighting.light_direction);
            reflInRWCB.light_dir = math::v4{-mLDirRWCB.x, -mLDirRWCB.y, -mLDirRWCB.z, 0.0f};
            reflInRWCB.light_color = settings_.lighting.light_color;
            reflInRWCB.current_buffer_index = cbIdx;
            reflection_module_->AddPasses(graph, ppInputRG, reflInRWCB);
        }

        // Fusion returns linear HDR even on Metal without world lights. A lightmap
        // in exclusive mode consumes deferred color directly and bypasses Fusion.
        const bool linearHDR = world_lights_enabled_ ||
            (fusionOut.output_tex != handles::INVALID_RESOURCE && !(lightmapOutRG.IsValid() && lmMutex));
        PostProcess::ToneMappingPassData toneOutRWCB;
        RGResourceHandle taaResolvedColorRWCB; // TONE_OFF 时 FinalBlit 的回退输入
        // 后处理链启用策略（2026-09-05 三次修正）：legacy（FinalBlit 直读
        // fusion 线性 HDR）使 ≥1.0 的像素全部贴白——同机位实测 Metal 贴白率
        // 27.5%/均值 131，Vulkan 0.7%/40（用户判定 Metal 过曝、Vulkan 偏暗，
        // 两者都是 raw 线性直出显示器的伪像）。2026-09-02 的全链楔死已无法
        // 复现（本日绑定守卫/围栏追踪/SceneData 对齐等修复后，全链 60s+
        // 稳定×2，贴白率 0.0%/2.2%）→ 默认启用全链（TAA+Bloom+ACES），
        // PRIMAL_LEGACY_POST=1 保留旧直出路径作逃生门。
        if (ppInputRG.IsValid() && !legacyPostRWCB) {
            auto velRWCB = graph.ImportResource("GBufferVelocity_TAA_RWCB", gpuDraw.GetGBufferVelocity());
            // Depth reprojection inputs — same gating as BuildRenderGraph.
            PostProcess::TAADepthInputs taaDepthRWCB;
            PostProcess::TAADepthInputs* taaDepthRWCBPtr = nullptr;
            if (device_->GetPlatform() == RHIPlatform::Vulkan ||
                device_->GetPlatform() == RHIPlatform::D3D12 || device_->GetPlatform() == RHIPlatform::Metal) {
                taaDepthRWCB.require_raster_jitter = true;
                taaDepthRWCB.currDepth = gpuDraw.GetGBufferDepthSampleable();
                taaDepthRWCB.current_depth_rg = gbufferDepthRG.IsValid() ? gbufferDepthRG :
                    graph.ImportResource("TAA_CanonicalDepth_RWCB",taaDepthRWCB.currDepth);
                taaDepthRWCB.raster_jitter_provider = [&gpuDraw,frame=static_cast<u32>(frameCount_)](math::v2& j) {
                    return gpuDraw.GetLastRasterJitterNDC(frame,j);
                };
                taaDepthRWCBPtr = &taaDepthRWCB;
            }
            {
                const auto prevDepthRWCB = depth_history_
                    ? depth_history_->GetPreviousFrameDepth(static_cast<u32>(frameCount_))
                    : nanite::DepthHistoryManager::DepthBuffer{};
                if (has_prev_taa_view_proj_ && prevDepthRWCB.is_valid &&
                    prevDepthRWCB.texture != handles::INVALID_RESOURCE &&
                    gpuDraw.GetGBufferDepthSampleable() != handles::INVALID_RESOURCE) {
                    const math::m4x4 currVP_RWCB = proj_matrix_ * view_matrix_;
                    taaDepthRWCB.currDepth = gpuDraw.GetGBufferDepthSampleable();
                    taaDepthRWCB.prevDepth = prevDepthRWCB.texture;
                    taaDepthRWCB.previous_depth_frame = prevDepthRWCB.frame_index;
                    taaDepthRWCB.currInvViewProj = Inverse(currVP_RWCB);
                    taaDepthRWCB.prevViewProj = prev_taa_view_proj_;
                    taaDepthRWCBPtr = &taaDepthRWCB;
                }
            }
            // TEMP diagnosis: TAA_OFF=1 bypasses the temporal accumulation.
            RGResourceHandle hdrCleanRWCB;
            if (taaOffRWCB) {
                hdrCleanRWCB = ppInputRG;
            } else {
                auto taaRWCB = PostProcess::AddTAAPass(graph, ppInputRG, velRWCB,
                    render_width_, render_height_, static_cast<u32>(frameCount_), taaDepthRWCBPtr, !fluid_preview_studio_, settings_.taa);
                hdrCleanRWCB = taaRWCB.output;
            }
            passcapture::Add(graph, ppInputRG, "taa-before", static_cast<u32>(frameCount_));
            passcapture::Add(graph, hdrCleanRWCB, "taa-after", static_cast<u32>(frameCount_));
            taaResolvedColorRWCB = hdrCleanRWCB;
            // P1-B/P3: 解析 TAA 输出物理纹理供下一帧 GI-PROBE 一次性读回。
            if (gi_probe_enabled_) {
                auto* res = graph.GetResource(taaResolvedColorRWCB);
                if (res) probe_taa_output_phys_ = res->GetPhysicalHandle();
            }

            const auto bloomRWCB = BloomInput(graph, hdrCleanRWCB, cbIdx, black_texture_);
            // FusionIndirect already owns AO/GI composition. ToneMapping only
            // receives those legacy inputs when Fusion was unavailable.
            const bool giAlreadyCompositedRWCB =
                fusionOut.output_tex != handles::INVALID_RESOURCE;
            // TONE_OFF=1 诊断开关（同 TAA_OFF/BLOOM_OFF）。
            toneOutRWCB = std::getenv("TONE_OFF")
                ? PostProcess::ToneMappingPassData{}
                : PostProcess::AddToneMappingPass(
                    graph, hdrCleanRWCB, bloomRWCB,
                    giAlreadyCompositedRWCB ? RGResourceHandle{} : ssaoOut.ssao_output,
                    giAlreadyCompositedRWCB ? RGResourceHandle{} : ssgiOut.ssgi_output,
                    velRWCB, static_cast<u32>(frameCount_), -1.0f, linearHDR);  // sun-audit P3: 绝对帧号
            passcapture::Add(graph, toneOutRWCB.output, "tone", static_cast<u32>(frameCount_));
    // ========================================================================
    // Step 10.55 (sun-audit P1 第二层): SC atlas card-space 定点读回
    // ========================================================================
    {
        struct ScLadderHit {
            u32 res = 0, ox = 0, oy = 0, axis = 0, dir = 0;
            float cx = 0, cy = 0, cz = 0;
            float u = 0, v = 0;   // 查询点在卡片内的归一坐标
            rhi::ResourceHandle buf{handles::INVALID_RESOURCE};
        };
        static std::vector<ScLadderHit> scLadderHits;
        static bool scLadderDone = false;

        // ② frame 382：映射打印（fence 已由 BeginFrame 等待，2 帧前拷贝完成）
        if (scLadderDone && !scLadderHits.empty() && frameCount_ == 382) {
            auto f16 = [](u16 h) {
                const u32 sign = (h >> 15) & 1u, ex = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
                if (ex == 0u) return 0.0f;
                u32 bits = (sign << 31) | ((ex + 112u) << 23) | (mant << 13);
                float f; std::memcpy(&f, &bits, 4); return f;
            };
            double bestMax = 0.0;
            for (auto& h : scLadderHits) {
                if (h.buf == handles::INVALID_RESOURCE) continue;
                const u64 bytes = u64(h.res) * h.res * 8;
                const u16* t = static_cast<const u16*>(device_->MapBuffer(h.buf, 0, bytes));
                if (!t) { device_->DestroyBuffer(h.buf); h.buf = handles::INVALID_RESOURCE; continue; }
                double sum = 0.0; float mx = 0.0f; u64 n = 0;
                float mr = 0, mg = 0, mb = 0;
                for (u32 y = 0; y < h.res; y += 2) {
                    for (u32 x = 0; x < h.res; x += 2) {
                        const u16* p = t + ((size_t)y * h.res + x) * 4;
                        const float r = f16(p[0]), g = f16(p[1]), b = f16(p[2]);
                        if (std::isnan(r)) continue;
                        const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        sum += lum; ++n;
                        if (lum > mx) { mx = lum; mr = r; mg = g; mb = b; }
                    }
                }
                // 查询点 (u,v) 处的定点纹素（3×3 邻域均值）
                const u32 tx = std::min(h.res - 1u, u32(h.u * h.res));
                const u32 ty = std::min(h.res - 1u, u32(h.v * h.res));
                double tsum = 0.0; float tmax = 0.0f; u32 tn = 0;
                float tr = 0, tg = 0, tb = 0;
                for (int oy2 = -1; oy2 <= 1; ++oy2) {
                    for (int ox2 = -1; ox2 <= 1; ++ox2) {
                        const int px = int(tx) + ox2, py = int(ty) + oy2;
                        if (px < 0 || py < 0 || px >= int(h.res) || py >= int(h.res)) continue;
                        const u16* p = t + ((size_t)py * h.res + px) * 4;
                        const float r = f16(p[0]), g = f16(p[1]), b = f16(p[2]);
                        if (std::isnan(r)) continue;
                        const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        tsum += lum; ++tn;
                        if (lum > tmax) { tmax = lum; tr = r; tg = g; tb = b; }
                    }
                }
                device_->UnmapBuffer(h.buf);
                device_->DestroyBuffer(h.buf);
                h.buf = handles::INVALID_RESOURCE;
                const double mean = n ? sum / n : 0.0;
                const double texelLum = tn ? tsum / tn : 0.0;
                bestMax = std::max(bestMax, double(mx));
                const char* axn = h.axis == 0 ? "X" : (h.axis == 1 ? "Y" : "Z");
                std::fprintf(stderr,
                    "[SCLadder] card axis=%s dir=%u res=%u atlas=(%u,%u) world=(%.2f,%.2f,%.2f) "
                    "queryUV=(%.2f,%.2f) texel_lum=%.4f maxTexel=(%.3f,%.3f,%.3f) "
                    "card_mean_lum=%.4f card_max_lum=%.4f\n",
                    axn, h.dir, h.res, h.ox, h.oy, h.cx, h.cy, h.cz,
                    h.u, h.v, texelLum, tr, tg, tb, mean, mx);
            }
            const char* verdict = bestMax >= 0.5 ? "sc_source_lit(A-excluded)"
                                : (bestMax < 0.1 ? "sc_source_dark" : "sc_source_dim");
            std::fprintf(stderr,
                "[SCLadderVerdict] best_card_max_lum=%.4f -> %s | "
                "若 sc_source_lit 且 GI_LADDER 判 A：命中/方向错（查卡片深度、SDF 覆盖）；"
                "若 sc_source_dark：查太阳方向/阴影/材质（SC 源面已暗）\n",
                bestMax, verdict);
            scLadderHits.clear();
        }

        // ① frame 380：CPU 卡片查找（与 SurfaceCacheCapture/LightEval 同一 uv
        // 约定）+ 记录卡片 rect 拷贝 pass。世界点 = 中央地面 ROI 中心视线 ∩
        // y=0 平面。
        if ([] { const char* v=std::getenv("GI_LADDER_DUMP"); return v && std::strcmp(v,"1")==0; }() && scLightingRG.IsValid() &&
            surface_cache_pass_ && frameCount_ == 380 && !scLadderDone) {
            const math::m4x4 invVP = Inverse(proj_matrix_ * view_matrix_);
            auto xform = [&invVP](float x, float y, float z, float out[4]) {
                const float xs[4] = {x, y, z, 1.0f};
                for (int rr = 0; rr < 4; ++rr) out[rr] = 0.0f;
                for (int cc = 0; cc < 4; ++cc)
                    for (int rr = 0; rr < 4; ++rr) out[rr] += math::elem(invVP, cc, rr) * xs[cc];
            };
            float n0[4], n1[4];
            xform(0.4727f * 2.0f - 1.0f, 1.0f - 2.0f * 0.9167f, 0.0f, n0);
            xform(0.4727f * 2.0f - 1.0f, 1.0f - 2.0f * 0.9167f, 1.0f, n1);
            const math::v3 p0{n0[0] / std::max(n0[3], 1e-6f), n0[1] / std::max(n0[3], 1e-6f), n0[2] / std::max(n0[3], 1e-6f)};
            const math::v3 p1{n1[0] / std::max(n1[3], 1e-6f), n1[1] / std::max(n1[3], 1e-6f), n1[2] / std::max(n1[3], 1e-6f)};
            math::v3 query{0.0f, 0.0f, 0.0f};
            if (std::abs(p1.y - p0.y) > 1e-5f) {
                const float t = (0.0f - p0.y) / (p1.y - p0.y);
                if (t > 0.0f) {
                    query.x = p0.x + (p1.x - p0.x) * t;
                    query.y = 0.0f;
                    query.z = p0.z + (p1.z - p0.z) * t;
                }
            }
            // GI_LADDER_QUERY=x,y,z：覆盖查询点（如直射光区旁的墙面/布料，
            // 审计分支"靠近直射区的表面是否收到 bounce"的定点测量）。
            if (const char* q = std::getenv("GI_LADDER_QUERY")) {
                float qx, qy, qz;
                if (std::sscanf(q, "%f,%f,%f", &qx, &qy, &qz) == 3) {
                    query = math::v3{qx, qy, qz};
                    std::fprintf(stderr, "[SCLadder] query overridden by GI_LADDER_QUERY=%s\n", q);
                }
            }
            std::fprintf(stderr,
                "[SCLadder] query world point = (%.3f, %.3f, %.3f) (ROI 中心视线 ∩ y=0)\n",
                query.x, query.y, query.z);

            const auto& cards = surface_cache_pass_->GetCardGenerator().GetCards();
            // 容差匹配：AABB 外 0.75u 内也算命中（墙面/布面是薄板，空中
            // 查询点贴面偏移可命中），按 AABB 距离升序取最近 4 张。
            constexpr float kMatchTol = 0.75f;
            struct RankedCard { float dist; float vol; const lumen::SurfaceCacheCard* p; };
            std::vector<RankedCard> ranked;
            for (const auto& card : cards) {
                const float cx = card.center.x, cy = card.center.y, cz = card.center.z;
                const float ex = card.extent.x, ey = card.extent.y, ez = card.extent.z;
                const float dx = std::max(std::abs(query.x - cx) - ex, 0.0f);
                const float dy = std::max(std::abs(query.y - cy) - ey, 0.0f);
                const float dz = std::max(std::abs(query.z - cz) - ez, 0.0f);
                const float dist = std::sqrt(dx*dx + dy*dy + dz*dz);
                if (dist <= kMatchTol) ranked.push_back({dist, ex * ey * ez, &card});
            }
            // 同距离时优先更小体积的卡片（贴墙/贴面薄板优先于庭院级巨卡）。
            // 比较器只用元素自身字段（std::sort 的枢轴临时副本上 &e-data()
            // 会越界——上一版UB）。
            std::sort(ranked.begin(), ranked.end(), [](const RankedCard& a, const RankedCard& b) {
                if (a.dist != b.dist) return a.dist < b.dist;
                return a.vol < b.vol;
            });
            for (const auto& rc : ranked) {
                const auto& [d, vol, pc] = rc;
                if (scLadderHits.size() >= 4) break;
                const auto& card = *pc;
                if (card.resolution == 0) continue;
                const float cx = card.center.x, cy = card.center.y, cz = card.center.z;
                const float ex = card.extent.x, ey = card.extent.y, ez = card.extent.z;
                const u32 axis = card.axis_direction & 0xFFu;
                const u32 dir = (card.axis_direction >> 8) & 0xFFu;
                float u = 0.0f, v = 0.0f;
                if (axis == 0) {
                    u = (query.y - cy) / (2.0f * ey) + 0.5f;
                    v = (query.z - cz) / (2.0f * ez) + 0.5f;
                } else if (axis == 1) {
                    u = (query.x - cx) / (2.0f * ex) + 0.5f;
                    v = (query.z - cz) / (2.0f * ez) + 0.5f;
                } else {
                    u = (query.x - cx) / (2.0f * ex) + 0.5f;
                    v = (query.y - cy) / (2.0f * ey) + 0.5f;
                }
                if (u <= 0.0f || u >= 1.0f || v <= 0.0f || v >= 1.0f) continue;
                ScLadderHit h;
                h.res = card.resolution; h.ox = card.atlas_offset_x; h.oy = card.atlas_offset_y;
                h.axis = axis; h.dir = dir; h.cx = cx; h.cy = cy; h.cz = cz;
                h.u = u; h.v = v;
                BufferDesc bd{};
                bd.size = u64(h.res) * h.res * 8;
                bd.bindFlags = (u32)BufferUsageFlags::TransferDst;
                bd.memoryUsage = GPUMemoryUsage::Readback;
                h.buf = device_->CreateBuffer(bd);
                if (h.buf != handles::INVALID_RESOURCE) scLadderHits.push_back(h);
            }
            scLadderDone = true;

            if (scLadderHits.empty()) {
                std::fprintf(stderr, "[SCLadder] no card AABB contains the query point\n");
            } else {
                struct SCLadderData { rhi::ResourceHandle atlas; };
                auto* hitsPtr = &scLadderHits;
                // atlas 物理句柄（三缓冲当前槽）；不通过 RG Read(CopySource)
                // 声明——与同帧其它 ShaderResource 读冲突会让 RG 状态解析
                // 死循环（实测 906% CPU 挂死）。改为 SideEffect pass + 主 cmd
                // 手动 SR→CopySource→SR 屏障（跟踪器在同一 CB 内解析）。
                const rhi::ResourceHandle atlasTex =
                    surface_cache_pass_->GetCacheView(static_cast<u32>(frameCount_)).lighting_atlas;
                graph.AddPass<SCLadderData>("SCLadderReadback",
                    rendergraph::RGPassType::Compute, rendergraph::RGPassCategory::Lighting,
                    [atlasTex](SCLadderData&, rendergraph::RenderGraphBuilder& builder) {
                        builder.SideEffect();
                    },
                    [atlasTex, hitsPtr](const SCLadderData&, rendergraph::RenderGraphContext& context) {
                        if (atlasTex == handles::INVALID_RESOURCE) return;
                        auto* cmd = context.cmdBuffer;
                        std::fprintf(stderr, "[SCLadder] readback pass executing, hits=%zu\n", hitsPtr->size());
                        ResourceBarrier toCopy{};
                        toCopy.resource = atlasTex;
                        toCopy.beforeState = ResourceState::ShaderResource;
                        toCopy.afterState = ResourceState::CopySource;
                        toCopy.subresource = 0xFFFFFFFF;
                        toCopy.queueFamily = 0xFFFFFFFF;
                        cmd->InsertBarrier(&toCopy, 1);
                        for (const auto& h : *hitsPtr) {
                            BufferTextureCopyRegion rr{};
                            rr.imageSubresource.layerCount = 1;
                            rr.imageOffset = {(int)h.ox, (int)h.oy, 0};
                            rr.imageExtent = {h.res, h.res, 1};
                            cmd->CopyTextureToBuffer(atlasTex, h.buf, &rr, 1);
                        }
                        ResourceBarrier toSR{};
                        toSR.resource = atlasTex;
                        toSR.beforeState = ResourceState::CopySource;
                        toSR.afterState = ResourceState::ShaderResource;
                        toSR.subresource = 0xFFFFFFFF;
                        toSR.queueFamily = 0xFFFFFFFF;
                        cmd->InsertBarrier(&toSR, 1);
                    });
            }
            }
        }
        }

        if (ShouldLogSunContract()) {
            LogSunContract(viewportLighting, view_matrix_, proj_matrix_,
                           GatherSunContractSizes(settings_, render_width_, render_height_,
                                                  &shadowOut, surface_cache_pass_.get(),
                                                  static_cast<u32>(frameCount_),
                                                  ddgi_pass_.get()),
                           static_cast<u32>(frameCount_), linearHDR,
                           world_lights_enabled_ ? &worldLights : nullptr, world_light_records_);
        }

        // Toon post process — mirrors BuildRenderGraph Step 10.6.
        RGResourceHandle postToonColorRWCB;
        if (toneOutRWCB.output.IsValid()) postToonColorRWCB = toneOutRWCB.output;
        if (toon_enabled_ && postToonColorRWCB.IsValid()) {
            auto toonDepthRWCB = graph.ImportResource("GBufferDepth_Toon_RWCB",
                                                      gpuDraw.GetGBufferDepthSampleable());
            auto toonNormalRWCB = graph.ImportResource("GBufferNormal_Toon_RWCB",
                                                       gpuDraw.GetGBufferNormal());
            auto toonOutRWCB = renderpass::AddToonPass(graph, postToonColorRWCB,
                                                       toonDepthRWCB, toonNormalRWCB,
                                                       toon_params_, cbIdx,
                                                       render_width_, render_height_);
            if (toonOutRWCB.toonOutput.IsValid()) postToonColorRWCB = toonOutRWCB.toonOutput;
        }

        // Geometry debug overlay — mirrors BuildRenderGraph Step 10.7.
        if (!strict_debug_capture_ && geometry_debug_settings_.enable && frame_view_ && postToonColorRWCB.IsValid()) {
            auto gbufferDepthGDRWCB = graph.ImportResource("GBufferDepth_GeometryDebug_RWCB",
                                                           gpuDraw.GetGBufferDepthSampleable());
            AddGeometryDebugPass(graph, postToonColorRWCB, gbufferDepthGDRWCB,
                                 *frame_view_, &geometry_debug_settings_);
        }

        // --- Pass Debug View（镜像 BuildRenderGraph Step 11 分支）---
        // blitBackbufferRG：本帧 BackBuffer 的 RG 节点（PassDebugView 与
        // FinalBlit 二选一产出；探针球 overlay 依赖它做 RG 排序）。
        // （声明已提升到分支选择前——跨 if/else 共享。）
        bool rwcbPassDebug = false;
        if (debug_view_ != static_cast<u32>(PassDebugView::Off) &&
            pass_debug_view_module_ && pass_debug_view_module_->IsInitialized()) {
            RGResourceHandle pdSource{}, pdId{}, pdDepth{};
            ResourceHandle pdInstances{handles::INVALID_RESOURCE};
            ResourceHandle pdAuxBuffer{handles::INVALID_RESOURCE};
            u32 pdAuxCount = 0;
            const auto passView = static_cast<PassDebugView>(debug_view_);
            const bool sourceMissing = strict_debug_capture_ &&
                ((passView == PassDebugView::SSAO && !ssaoOut.ssao_output.IsValid()) ||
                 ((passView == PassDebugView::SPGI || passView == PassDebugView::SPGIRaw) &&
                  !spgiOut.gi_output.IsValid()));
            if (!sourceMissing && ResolvePassDebugViewSource(graph, cbIdx, deferredOut, fusionOut, fuseGI,
                                           pdSource, pdId, pdDepth, pdInstances,
                                           pdAuxBuffer, pdAuxCount)) {
                PassDebugViewInputs dvIn;
                dvIn.source_rg = pdSource;
                dvIn.id_rg = pdId;
                dvIn.depth_rg = pdDepth;
                dvIn.instance_buffer = pdInstances;
                dvIn.aux_buffer = pdAuxBuffer;
                dvIn.aux_count = pdAuxCount;
                dvIn.backbuffer_rg = graph.ImportResource("BackBuffer", target);
                dvIn.current_buffer_index = cbIdx;
                dvIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
                dvIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
                dvIn.view = static_cast<PassDebugView>(debug_view_);
                if (strict_debug_capture_) dvIn.draw_recorded = &debug_view_drawn_;
                dvIn.inv_view_proj = proj_matrix_ * view_matrix_;
                dvIn.proj = proj_matrix_;
                dvIn.near_plane = 0.1f;
                dvIn.far_plane = 1000.0f;
                dvIn.instance_count = gpuDraw.GetMergedInstanceCount();
                // BackBuffer 实际格式（RGBA16F 离屏 RT 需要对应管线变体）。
                dvIn.output_format = targetDesc.format;
                pass_debug_view_module_->AddPass(graph, dvIn);
                blitBackbufferRG = dvIn.backbuffer_rg;
                rwcbPassDebug = true;
            } else if (!debug_view_fallback_warned_) {
                debug_view_fallback_warned_ = true;
                PRIMAL_LOG_STREAM(Info, "Render")
                    << "[Pipeline] PassDebugView '" << GetPassDebugViewName(debug_view_)
                    << "' target unavailable this frame — falling back to FinalBlit" << std::endl;
            }
        }

        // --- Final Blit → backbuffer ---
        if (!rwcbPassDebug) {
        FinalBlitInputs blitIn;
        // Prefer the Toon-processed frame (== toneOutRWCB.output when toon is off);
        // fall back to HDR composite if PostProcess was skipped. 注意：这里只决定
        // RG 句柄——物理句柄由 FinalBlit 在 exec 时解析（瞬态纹理 AddPass 时
        // 尚未分配，预解析拿到 INVALID 曾令后处理链整体被裁剪，见 FinalBlitModule）。
        if (postToonColorRWCB.IsValid()) {
            blitIn.input_rg = postToonColorRWCB;
        }
        // TONE_OFF 诊断路径：ToneMapping 被跳过时直读 TAA 解析后的 HDR。
        if (!blitIn.input_rg.IsValid() && taaResolvedColorRWCB.IsValid()) {
            blitIn.input_rg = taaResolvedColorRWCB;
        }
        if (!blitIn.input_rg.IsValid() &&
            fusionOut.output_tex != handles::INVALID_RESOURCE) {
            blitIn.input_rg = fusionOut.output_rg;
            blitIn.input_tex = fusionOut.output_tex;
        }
        if (!blitIn.input_rg.IsValid() &&
            deferredOut.deferred_output_tex != handles::INVALID_RESOURCE) {
            blitIn.input_rg = deferredOut.deferred_output_rg;
            blitIn.input_tex = deferredOut.deferred_output_tex;
        }
        if (BlitRawLightingDebug(device_->GetPlatform(), world_lights_enabled_)) {
            blitIn.input_rg = deferredOut.deferred_output_rg;
            blitIn.input_tex = deferredOut.deferred_output_tex;
        }
        if (strict_debug_capture_ && debug_view_ == 0) {
            // Require the current post-process output for a normal capture.
            if (!postToonColorRWCB.IsValid()) blitIn.input_rg = {};
            else blitIn.input_rg = postToonColorRWCB;
            blitIn.input_tex = handles::INVALID_RESOURCE;
            blitIn.draw_recorded = &debug_view_drawn_;
        }
        blitIn.output_format = targetDesc.format;
        blitIn.backbuffer_rg = graph.ImportResource("BackBuffer", target);
        blitIn.current_buffer_index = cbIdx;
        blitIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
        blitIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
        // R2.1 神经帧生成（RenderWithCommandBuffer 路径，同 BuildRenderGraph）。
        if (!strict_debug_capture_ && neural_framegen_module_ && neural_framegen_module_->IsInitialized()) {
            NeuralFrameGenInputs fgIn;
            fgIn.blit_input = blitIn.input_rg;
            fgIn.render_width = blitIn.render_width;
            fgIn.render_height = blitIn.render_height;
            fgIn.current_buffer_index = cbIdx;
            fgIn.present_interpolated = framegen_present_;
            fgIn.camera_cut = camera_cut_this_frame_;
            const auto candidate = neural_framegen_module_->AddPass(graph, fgIn);
            if (candidate.IsValid()) {
                blitIn.input_rg = candidate;
                blitIn.input_tex = handles::INVALID_RESOURCE;
            }
        }
        final_blit_module_->AddPass(graph, blitIn);
        blitBackbufferRG = blitIn.backbuffer_rg;
        } // !rwcbPassDebug

        // M8/T8.5: probe sphere overlay (RenderWithCommandBuffer path — the
        // Sponza test drives THIS entrypoint; mirrors the BuildRenderGraph
        // injection at the end of its Step 11).
        {
            static bool psLogged = false;
            if (!psLogged) {
                psLogged = true;
                const bool modOk = probe_sphere_module_ && probe_sphere_module_->IsInitialized();
                const bool ddgiOk = ddgi_pass_ && ddgi_pass_->IsInitialized();
                PRIMAL_LOG_STREAM(Error, "Render") << "[ProbeSpheres] RWCB injection: enabled=" << probe_sphere_debug_
                          << " module=" << (modOk ? "ok" : "missing")
                          << " ddgi=" << (ddgiOk ? "ok" : "missing")
                          << " probes=" << (ddgiOk ? ddgi_pass_->GetVolumeData().ProbeCountTotal : 0u)
                          << std::endl;
            }
        }
        if (!strict_debug_capture_ && probe_sphere_debug_ && probe_sphere_module_ && probe_sphere_module_->IsInitialized() &&
            ddgi_pass_ && ddgi_pass_->IsInitialized()) {
            const auto& volPS = ddgi_pass_->GetVolumeData();
            if (volPS.ProbeCountTotal > 0) {
                DebugProbeSphereInputs psIn;
                // WRITE a fresh alias of the swapchain image; declare READ on
                // the blit's output node so the RG serializes after FinalBlit
                // (a bare alias has no edge and the blit would overwrite us).
                psIn.backbuffer_rg = graph.ImportResource("BackBuffer_ProbeSphere", target);
                psIn.blit_output_rg = blitBackbufferRG;
                psIn.current_buffer_index = cbIdx;
                psIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
                psIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
                psIn.view_matrix = view_matrix_;
                psIn.proj_matrix = proj_matrix_;
                psIn.camera_position = {camera_position_.x, camera_position_.y,
                                        camera_position_.z, 0.0f};
                math::v3 toLightPS = -Normalize(settings_.lighting.light_direction);
                psIn.sun_dir = {toLightPS.x, toLightPS.y, toLightPS.z, 0.0f};
                psIn.probe_origin = {volPS.ProbeOrigin.x, volPS.ProbeOrigin.y,
                                     volPS.ProbeOrigin.z};
                psIn.probe_counts[0] = ddgi_pass_->GetParams().probe_count_x;
                psIn.probe_counts[1] = ddgi_pass_->GetParams().probe_count_y;
                psIn.probe_counts[2] = ddgi_pass_->GetParams().probe_count_z;
                psIn.probe_count = volPS.ProbeCountTotal;
                psIn.probe_spacing = ddgi_pass_->GetParams().probe_spacing;
            // [P0 2026-09-21] RWCB 注入点补 SH9 句柄——radiance/confidence/
            // variance 模式的 DDGI 腿需要它切换 irradiance 管线。绑上一完成
            // 帧槽（(cbIdx+2)%3 ≡ cbIdx-2：DDGI 当帧槽在 overlay 采样时点
            // 尚未落笔，实测绑当帧槽得全黑球）。
            psIn.irradiance_buffer =
                ddgi_pass_->GetIrradianceBufferBySlot((cbIdx + 2u) % 3u);
            // [④ 2026-09-21] moments（confidence/variance 模式数据源）——
            // 同上一完成帧槽。
            psIn.ddgi_depth_buffer =
                ddgi_pass_->GetDepthBufferBySlot((cbIdx + 2u) % 3u);
                // 2026-09-17 审计 §8.3：relocated origins CPU 读回（60 帧后到
                // 达，版本变化触发 VB 重建）→ 球体按 绿/黄/红/灰 状态着色。
                u32 originStateCount = 0, originStateVersion = 0;
                if (const math::v4* originStates =
                        ddgi_pass_->GetRelocatedOriginsCpu(originStateCount, originStateVersion)) {
                    psIn.origin_states = originStates;
                    psIn.origin_states_count = originStateCount;
                    psIn.origin_states_version = originStateVersion;
                }
                probe_sphere_module_->AddPass(graph, psIn);
            }
        }

        // [WRC] WRC 探针球 overlay（RWCB 镜像——Sponza 测试驱动本入口）。
        if (!strict_debug_capture_ && wrc_probe_debug_ && probe_sphere_module_ && probe_sphere_module_->IsInitialized() &&
            probe_sphere_module_->HasWrcPipeline() &&
            wrc_volumes_[0] && wrc_volumes_[0]->IsInitialized()) {
            const auto& wrcParams = wrc_volumes_[0]->GetParams();
            const u32 wrcProbeCount = wrc_volumes_[0]->GetProbeCountTotal();
            if (wrcProbeCount > 0) {
                DebugProbeSphereInputs wpIn;
                wpIn.backbuffer_rg = graph.ImportResource("BackBuffer_WRCProbeSphere", target);
                wpIn.blit_output_rg = blitBackbufferRG;
                wpIn.current_buffer_index = cbIdx;
                wpIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
                wpIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
                wpIn.view_matrix = view_matrix_;
                wpIn.proj_matrix = proj_matrix_;
                wpIn.camera_position = {camera_position_.x, camera_position_.y,
                                        camera_position_.z, 0.0f};
                math::v3 toLightW = -Normalize(settings_.lighting.light_direction);
                wpIn.sun_dir = {toLightW.x, toLightW.y, toLightW.z, 0.0f};
                const math::v3 wrcOrigin = wrc_volumes_[0]->GetVolumeOrigin();
                wpIn.probe_origin = wrcOrigin;
                wpIn.probe_counts[0] = wrcParams.probe_count_x;
                wpIn.probe_counts[1] = wrcParams.probe_count_y;
                wpIn.probe_counts[2] = wrcParams.probe_count_z;
                wpIn.probe_count = wrcProbeCount;
                wpIn.probe_spacing = wrcParams.probe_spacing;
                wpIn.wrc_data_buffer = wrc_volumes_[0]->GetProbeDataBuffer();
                wpIn.depth_rg = graph.ImportResource("GBufferDepth_WRCProbeSpheres",
                                                     gpuDraw.GetGBufferDepthSampleable());
                wpIn.depth_width = render_width_;
                wpIn.depth_height = render_height_;
                probe_sphere_module_->AddPass(graph, wpIn);
            }
        }

        if (!strict_debug_capture_ && ui_overlay_module_ && ui_overlay_module_->IsInitialized() && ui_overlay_module_->HasContent()) {
            UiOverlayInputs uiIn;
            uiIn.backbuffer_rg = graph.ImportResource("BackBuffer_UiOverlay", target);
            uiIn.blit_output_rg = blitBackbufferRG;
            uiIn.current_buffer_index = cbIdx;
            uiIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
            uiIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
            uiIn.output_format = targetDesc.format;
            ui_overlay_module_->AddPass(graph, uiIn);
        }

        // DDGI dispatch（trace/finalize/update，裸 compute）→ render graph
        // （GIGather/Fusion 等读 DDGI 输出）：必须隔 encoder 边界保证
        // 写读有序——同一 encoder 内无 barrier 则 Metal 可能并发调度，
        // 表现为 GI 闪烁。MoltenVK 自动插 barrier 所以 Vulkan 不闪。
        cmd->MemoryBarrier(
            PipelineStage::ComputeShader, PipelineStage::ComputeShader,
            AccessFlag::ShaderWrite, AccessFlag::ShaderRead);

        graph.Compile();
        RecordWorldLightingInputs(cmd);
        graph.SetTrackedRecordingSlot(cbIdx);
        const bool executed = graph.ExecuteChecked(cmd);
        if (!executed || (borrowed_light_slots_ && light_slots_.Pending() &&
                          !light_slots_.Executed(cbIdx, lightRecording.serial))) {
            DiscardCurrentRecording(cbIdx);
            requires_recording_rebuild_ = true;
            PRIMAL_LOG_STREAM(Error, "Render") << (executed
                ? "[SurfaceCache] borrowed graph recording failed" : "[RenderGraph] recording failed");
            return;
        }
        AuditGraphTiming(graph, frameCount_, "with_command_buffer");
        ReportGraphPassTimes(graph);
        stats_.passExecutionTimes = graph.GetPassExecutionTimes();
        stats_.timestampRecordingSequence = graph.GetTimestampRecordingSequence();
        stats_.timestampResolvedSequence = graph.GetTimestampResolvedSequence();
        stats_.timestampResultsFresh = graph.HasFreshTimestampResults();
        stats_.timestampQueryReadOk = graph.WasTimestampQueryReadSuccessful();
        stats_.timestampQueryReadCpuMs = graph.GetTimestampQueryReadCpuMs();
        stats_.timestampReadMin = graph.GetTimestampReadMin();
        stats_.timestampReadMax = graph.GetTimestampReadMax();
        stats_.timestampPreviousBound = graph.GetTimestampPreviousBound();
        CaptureDrawGBuffer(device_, cmd, gpuDraw, scene_snapshot_.get());


        // Depth history for TAA reprojection — mirrors Render()'s end-of-frame
        // store. RWCB's command buffer is caller-owned; the store only records
        // into it, submission stays with the caller.
        if (depth_history_ && gpuDraw.IsInitialized()) {
            if (depth_history_->StoreCurrentFrameDepth(gpuDraw.GetGBufferDepthSampleable(), cmd, static_cast<u32>(frameCount_))) {
                prev_taa_view_proj_ = proj_matrix_ * view_matrix_;
                has_prev_taa_view_proj_ = true;
            }
        }
    } else if (!wants_gbuffer && final_blit_module_) {
        // T4.6.5 part 39: VisibilityBufferOnly path. Stage2 rasterized into
        // visibility_buffer_, ResolveVisibilityBuffer (auto-called in
        // gpuDraw.Execute) wrote resolve_output_texture_. Skip Shadow +
        // Deferred + SSAO + Fusion entirely; FinalBlit reads resolve_output_texture_
        // directly as the backbuffer source.
        renderGraph_->Clear(bufferIndex);
        auto& graph = *renderGraph_;

        FinalBlitInputs blitIn;
        blitIn.input_rg = graph.ImportResource("ResolveOutput_DL", gpuDraw.GetResolveOutputTexture());
        blitIn.input_tex = gpuDraw.GetResolveOutputTexture();
        blitIn.output_format = targetDesc.format;
        blitIn.backbuffer_rg = graph.ImportResource("BackBuffer", target);
        blitIn.current_buffer_index = cbIdx;
        blitIn.render_width = target_width_ > 0 ? target_width_ : render_width_;
        blitIn.render_height = target_height_ > 0 ? target_height_ : render_height_;
        // R2.1 神经帧生成（RenderWithCommandBuffer 路径，同 BuildRenderGraph）。
        if (neural_framegen_module_ && neural_framegen_module_->IsInitialized()) {
            NeuralFrameGenInputs fgIn;
            fgIn.blit_input = blitIn.input_rg;
            fgIn.render_width = blitIn.render_width;
            fgIn.render_height = blitIn.render_height;
            fgIn.current_buffer_index = cbIdx;
            fgIn.present_interpolated = framegen_present_;
            fgIn.camera_cut = camera_cut_this_frame_;
            const auto candidate = neural_framegen_module_->AddPass(graph, fgIn);
            if (candidate.IsValid()) {
                blitIn.input_rg = candidate;
                blitIn.input_tex = handles::INVALID_RESOURCE;
            }
        }
        final_blit_module_->AddPass(graph, blitIn);
        blitBackbufferRG = blitIn.backbuffer_rg;

        graph.Compile();
        graph.Execute(cmd);
        AuditGraphTiming(graph, frameCount_, "with_command_buffer");
        ReportGraphPassTimes(graph);
        stats_.passExecutionTimes = graph.GetPassExecutionTimes();
        stats_.timestampRecordingSequence = graph.GetTimestampRecordingSequence();
        stats_.timestampResolvedSequence = graph.GetTimestampResolvedSequence();
        stats_.timestampResultsFresh = graph.HasFreshTimestampResults();
        stats_.timestampQueryReadOk = graph.WasTimestampQueryReadSuccessful();
        stats_.timestampQueryReadCpuMs = graph.GetTimestampQueryReadCpuMs();
        stats_.timestampReadMin = graph.GetTimestampReadMin();
        stats_.timestampReadMax = graph.GetTimestampReadMax();
        stats_.timestampPreviousBound = graph.GetTimestampPreviousBound();

        // Depth history for TAA reprojection — mirrors Render()'s end-of-frame
        // store. RWCB's command buffer is caller-owned; the store only records
        // into it, submission stays with the caller.
        if (depth_history_ && gpuDraw.IsInitialized()) {
            if (depth_history_->StoreCurrentFrameDepth(gpuDraw.GetGBufferDepthSampleable(), cmd, static_cast<u32>(frameCount_))) {
                prev_taa_view_proj_ = proj_matrix_ * view_matrix_;
                has_prev_taa_view_proj_ = true;
            }
            // NR transformer 推理已移入上方 wants_gbuffer 分支的 RG 建图段
            //（:5206 附近）——Execute 之后 AddPass 不进图，勿在此重复。
        }
    } else {
        // Fallback: manual blit GBuffer albedo to backbuffer
        RenderPassDesc rpDesc{};
        rpDesc.colorAttachments.resize(1);
        rpDesc.colorAttachments[0].texture = target;
        rpDesc.colorAttachments[0].loadOp = LoadAction::Clear;
        rpDesc.colorAttachments[0].clearValue.color = math::v4{0.0f, 0.0f, 0.0f, 1.0f};
        rpDesc.colorAttachments[0].storeOp = StoreAction::Store;
        cmd->BeginRenderPass(rpDesc);

        auto blitPipeline = final_blit_module_ ? final_blit_module_->GetPipeline(targetDesc.format) : handles::INVALID_PIPELINE;
        auto blitLayout = final_blit_module_ ? final_blit_module_->GetPipelineLayout() : handles::INVALID_PIPELINE_LAYOUT;
        auto blitDescSet = final_blit_module_ ? final_blit_module_->GetDescriptorSet(cbIdx) : handles::INVALID_DESCRIPTOR_SET;

        if (blitPipeline != handles::INVALID_PIPELINE) {
            WriteDescriptorSet write{};
            DescriptorImageInfo imgInfo{};
            write.dstSet = blitDescSet;
            write.dstBinding = 0;
            write.dstArrayElement = 0;
            write.descriptorCount = 1;
            write.descriptorType = DescriptorType::SampledImage;
            // T4.6.5 part 39: fallback path fires only when final_blit_module_
            // is null (subsystems not initialized). In that case render_mode_
            // is at its default GBuffer; pick the right source texture anyway
            // for defensive correctness.
            imgInfo.imageView = wants_gbuffer ? gpuDraw.GetGBufferAlbedo()
                                              : gpuDraw.GetResolveOutputTexture();
            imgInfo.imageLayout = ResourceState::ShaderResource;
            write.imageInfo = &imgInfo;
            device_->UpdateDescriptorSets(1, &write);

            u32 blitW = target_width_ > 0 ? target_width_ : render_width_;
            u32 blitH = target_height_ > 0 ? target_height_ : render_height_;
            cmd->SetViewport({{0, 0}, {static_cast<float>(blitW), static_cast<float>(blitH)}, 0, 1});
            cmd->SetScissor({{0, 0}, {blitW, blitH}});
            cmd->BindGraphicsPipeline(blitPipeline);
            const DescriptorSetHandle sets[] = { blitDescSet };
            cmd->BindDescriptorSets(PipelineBindPoint::Graphics, blitLayout, 0, 1, sets, 0, nullptr);
            cmd->Draw(3, 0, 1, 0);
        }

        cmd->EndRenderPass();
    }

    const auto& cmdStats = cmd->GetStats();
    stats_.drawCallCount = cmdStats.drawCallCount;
    stats_.gpuFrameTimeMs = cmdStats.commandExecutionTime;

    if (borrowed_light_slots_) {
        light_recording_ = lightRecording;
        borrowed_slot_ = cbIdx;
    }
    frameCount_++;

    // Drain queued streaming-mesh destroys. Safe on Metal due to in-flight
    // resource retention (the command buffer for this frame has not yet been
    // submitted — submission happens in the caller, e.g. TestPCGScatter).
    pcg::GPUMesher::Get().DrainDeferredDestroys();
    scene.ClearTombstonedStreamingMeshes();

    auto endTime = std::chrono::high_resolution_clock::now();
    stats_.cpuFrameTimeMs = std::chrono::duration<double, std::milli>(endTime - startTime).count();
}

// ============================================================================
// Render (legacy — creates/destroys CB per frame)
// ============================================================================

void StandardRenderPipeline::Render(RenderScene& scene, RenderView& view,
                                     ResourceHandle target, const TextureDesc& targetDesc,
                                     SyncHandle signalFence) {
    cpu_stall_audit::RunGuard cpuAudit(frameCount_);
    if (borrowed_light_slots_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[SurfaceCache] synchronous Render on a borrowed-command pipeline";
        return;
    }
    geometry_frame_deferred_ = false;
    retry_reason_ = RetryReason::None;
    if (!CanRecordFrame() || !RecoverPendingSubmission() || !PrepareViewportResources()) return;
    if(environment_visibility_module_)environment_visibility_module_->ResetPairReceipt();
    if (gi_gather_module_) { gi_gather_module_->ResetCrossRayPairReceipt(); gi_gather_module_->ResetInstancePayloadReceipt(); gi_gather_module_->ResetEqualBoxReceipt(); gi_gather_module_->ResetGeometryCompactTraversalUsed(); gi_gather_module_->ResetGeometryUpperBVHUsed(); gi_gather_module_->ResetGeometryQueryKernelUsed(); gi_gather_module_->ResetGeometryBoundsFirstUsed(); }
    if (product_world_gi_ && model_lods_.empty()) SyncEntitiesToRenderScene(scene);
    {
        cpu_stall_audit::Scope phase("render.scene_change");
        if (!OnSceneChanged(scene, current_scene_ == nullptr)) {
            geometry_frame_deferred_ = true;
            return;
        }
    }
    current_scene_ = &scene;
    frame_view_ = &view;  // consumed by the optional GeometryDebug overlay
    auto startTime = std::chrono::high_resolution_clock::now();
    if (!device_ || !renderGraph_) return;

    u32 cbIdx = static_cast<u32>(frameCount_ % 3);

    if (targetDesc.size.x > 0 && targetDesc.size.y > 0) {
        target_width_ = targetDesc.size.x;
        target_height_ = targetDesc.size.y;
    }

    PollResourceSubmissions(cbIdx);
    p0rg::Scope observeGraph(renderGraph_.get(), "render", frameCount_, cbIdx,
                             render_width_, render_height_, targetDesc.size.x, targetDesc.size.y,
                             viewport_size_changed_, settings_.quality.enable_ssao && !screen_space_ao_suspended_);
    if (settings_dirty_ && !ApplyConfigChanges()) return;
    if (!(editor_mode_ && forward_renderer_)) CaptureWorldLights(scene);
    FrameCommand main;
    const auto markRecording = [&] {
        cpuAudit.BeginResult(true);
        cpu_stall_audit::BindSlot(cbIdx, 0, false, false);
    };
    const auto discardPrefix = [&] {
        if (!main.cmd) return;
        if (!main.cmd->End()) retry_reason_ = RetryReason::None;
        device_->DestroyCommandBuffer(main.owned);
        lumencompare::DiscardPending(device_);
    };
    {
        cpu_stall_audit::Scope phase("render.update_per_frame");
        geometry_frame_deferred_ = !UpdatePerFrame(scene, view, true, cbIdx, &main);
        if (main.cmd) markRecording();
        if (geometry_frame_deferred_) {
            discardPrefix();
            return;
        }
    }

    // --- Editor mode: lightweight forward rendering ---
    if (editor_mode_ && forward_renderer_) {
        CommandBufferHandle cmdHandle = device_->CreateCommandBuffer(CommandQueueType::Graphics);
        if (cmdHandle == handles::INVALID_COMMAND_BUFFER) return;

        RHICommandBuffer* cmd = GetCommandBuffer(cmdHandle);
        if (!cmd || !cmd->Initialize() || !cmd->Begin()) {
            if (cmd) device_->DestroyCommandBuffer(cmdHandle);
            return;
        }

        cpuAudit.BeginResult(true);
        cpu_stall_audit::BindSlot(cbIdx, 0, false, false);
        // Sync entities to RenderScene
        if (model_lods_.empty()) {
            SyncEntitiesToRenderScene(scene);
        }
        forward_renderer_->SetRenderScene(&scene);
        // Sync geometry entities for line overlay
        if (!geometry_entity_ids_.empty()) {
            forward_renderer_->SetGeometryEntities(geometry_entity_ids_);
        }

        forward_renderer_->Render(cmd, view_matrix_, proj_matrix_, camera_position_,
                                  target, cbIdx % 3, targetDesc.format, {target_width_, target_height_});
        if (!strict_debug_capture_ && ui_overlay_module_ && ui_overlay_module_->HasContent())
            ui_overlay_module_->Render(cmd, target, cbIdx, target_width_, target_height_, targetDesc.format);

        // PCG SDF: dispatch voxelization + issue readback after scene render
        auto& gsdf = nanite::GlobalSDF::Get();
        static int s_guard_checks = 0;
        if (s_guard_checks < 3) {
            PRIMAL_LOG_STREAM(Info, "Render") << "[StdPipeline] DispatchVoxelization guard #" << s_guard_checks
                      << " readback_init=" << pcg_sdf_readback_initialized_
                      << " sdf_init=" << gsdf.IsInitialized()
                      << " vox_ready=" << gsdf.IsVoxelizationReady()
                      << " editor_mode=" << editor_mode_
                      << std::endl;
            ++s_guard_checks;
        }
        // Forward has no Nanite upload. A previous deferred frame's bindings
        // can already have been released when Stop removes the Play meshes.
        if (auto* provider = gsdf.GetDataProvider();
            pcg_sdf_readback_initialized_ && gsdf.IsInitialized() && provider && provider->IsReady()) {
            gsdf.DispatchVoxelization(cmd, 0, cbIdx);
            pcg_sdf_readback_.IssueReadback(cmd, gsdf.GetCascade(0).sdf_texture);
        }

        QueueSubmitInfo submitInfo{};
        submitInfo.cmdBuffer = cmdHandle;
        submitInfo.signalFence = signalFence;
        bool submitted = false;
        {
            cpu_stall_audit::Scope phase("render.end_submit");
            if (!cmd->End()) {
                DiscardCurrentRecording(cbIdx);
                device_->DestroyCommandBuffer(cmdHandle);
                return;
            }
            submitted = device_->Submit(submitInfo);
            cpuAudit.SubmitResult(submitted);
        }
        {
            cpu_stall_audit::Scope phase("render.finish_submission");
            if (!FinishOffscreenSubmission(cbIdx, signalFence, cmdHandle, submitted)) return;
        }
        device_->DestroyCommandBuffer(cmdHandle);

        frameCount_++;

        // Frame boundary: drain deferred-destroy queue from GPUMesher.
        pcg::GPUMesher::Get().DrainDeferredDestroys();
        scene.ClearTombstonedStreamingMeshes();

        auto endTime = std::chrono::high_resolution_clock::now();
        stats_.cpuFrameTimeMs = std::chrono::duration<double, std::milli>(endTime - startTime).count();
        cpuAudit.ReachedFrameTail();
        return;
    }

    auto& gpuDraw = nanite::GPUDrivenDrawPipeline::Get();
    const char* early = std::getenv("PRIMAL_NANITE_EARLY_SUBMIT");
    // A mixed single-batch view binds all material pages up front. Leave
    // masked coverage in the original draw and only change the queue boundary.
    const char* mixedOpt = std::getenv("PRIMAL_NANITE_EARLY_MIXED");
    const bool mixedPrefix = mixedOpt && std::strcmp(mixedOpt, "1") == 0 &&
        !main.cmd && culling_pipeline_ && scene_snapshot_ &&
        culling_pipeline_->PreferMixedStatic(*scene_snapshot_);
    const bool canSplit = (!early || std::strcmp(early, "1") == 0) && !editor_mode_ && UsesWorldSurfaceMaterials() &&
        device_->GetPlatform() == RHIPlatform::Vulkan && (batch_main_view_ || gpuDraw.HasDagGeometry()) && !meshlet_page_draw_ &&
        (gpuDraw.HasOpaqueWorldCoverage() || mixedPrefix || gpuDraw.HasDagGeometry());
    const char* p0 = std::getenv("PRIMAL_NANITE_SUBMIT_P0");
    const bool reuseNanite = canSplit && (!p0 || std::strcmp(p0, "1") == 0) &&
        !main.cmd && culling_pipeline_ && nanite::GlobalSDF::Get().IsInitialized();
    PointCellBuild pointBuild;
    const auto prepare = [&] {
        renderGraph_->Clear(cbIdx);
        current_output_format_ = targetDesc.format;
        if (!BuildRenderGraph(target, cbIdx, main.batchesRecorded, pointBuild, reuseNanite)) return false;
        renderGraph_->Compile();
        return true;
    };
    // Render owns the whole graphics frame, including the final completion
    // wait. A borrowed command has no such guarantee and stays synchronous.
    // Submit skinning before graph construction for the opaque Vulkan path
    // regardless of timing. Only audit mode attaches extra query pairs.
    struct SkinSubmission {
        RHIDeviceBase& device;
        CommandBufferHandle handle{handles::INVALID_COMMAND_BUFFER};
        RHICommandBuffer* cmd{};
        bool pending{};
        ~SkinSubmission() {
            if (handle == handles::INVALID_COMMAND_BUFFER) return;
            // An early failure may have skipped the final queue fence.
            if (pending && !cmd->WaitForCompletion()) device.WaitIdle();
            device.DestroyCommandBuffer(handle);
        }
    } skin{*device_};
    const bool hasSkin = gpuDraw.IsInitialized() && !gpuDraw.IsDagStreaming() && scene_snapshot_ && gpuDraw.HasMergedSkinning();
    const bool recordSkin = hasSkin && (device_->GetPlatform() == RHIPlatform::Vulkan ||
                                        device_->GetPlatform() == RHIPlatform::Metal);
    const bool separate = recordSkin && device_->GetPlatform() == RHIPlatform::Vulkan &&
                          (reuseNanite || CommandGpuTiming::WholeFrameRequested());
    const bool cachedSkin = reuseNanite && spare_skin_ != handles::INVALID_COMMAND_BUFFER;
    const bool cachedPrefix = reuseNanite && spare_nanite_ != handles::INVALID_COMMAND_BUFFER;
    const bool cachedLighting = reuseNanite && spare_lighting_ != handles::INVALID_COMMAND_BUFFER;
    bool built = true;
    if (separate) {
        skin.handle = cachedSkin ? std::exchange(spare_skin_, handles::INVALID_COMMAND_BUFFER)
                                 : device_->CreateCommandBuffer(CommandQueueType::Graphics);
        skin.cmd = skin.handle == handles::INVALID_COMMAND_BUFFER ? nullptr : GetCommandBuffer(skin.handle);
        built = skin.cmd && (cachedSkin || skin.cmd->Reset()) && skin_command_timing_.BeginCommand(*device_, *skin.cmd)
            && gpuDraw.UpdateMergedSkinning(*scene_snapshot_, skin.cmd, cbIdx);
        if (built) {
            skin_command_timing_.End(*skin.cmd);
            built = skin.pending = skin.cmd->End() && skin.cmd->Submit(0);
        }
    } else if (!recordSkin && gpuDraw.IsInitialized() && !gpuDraw.IsDagStreaming() && scene_snapshot_) {
        built = gpuDraw.UpdateMergedSkinning(*scene_snapshot_);
    }
    if (built) built = prepare();
    if (!built) {
        DiscardCurrentRecording(cbIdx);
        discardPrefix();
        return;
    }

    recorded_temporal_ = true;
    if (!main.cmd) {
        if (!BeginMainCommand(main, main_command_timing_, reuseNanite ? &spare_nanite_ : nullptr)) {
            DiscardCurrentRecording(cbIdx);
            return;
        }
        markRecording();
    }
    if (recordSkin && !separate && !gpuDraw.UpdateMergedSkinning(*scene_snapshot_, main.cmd, cbIdx)) {
        DiscardCurrentRecording(cbIdx);
        discardPrefix();
        return;
    }
    RecordWorldLightingInputs(main.cmd);
    renderGraph_->SetTrackedRecordingSlot(cbIdx);
    // Submit the entire camera prefix, including any complementary draw and HZB rebuild.
    const auto& passes = renderGraph_->GetPasses();
    u32 prefixPasses = 0;
    bool rendered = false;
    while (prefixPasses < passes.size()) {
        const auto& name = passes[prefixPasses]->GetName();
        if (name == "GlobalSDF_Voxelization") break;
        if (name != "NaniteCulling" && name != "NaniteSceneRender" && name != "HZBBuild" &&
            name != "NaniteHzbPass2Cull" && name != "NaniteHzbPass2Draw" && name != "HZBBuildPass2") break;
        rendered |= name == "NaniteSceneRender";
        ++prefixPasses;
    }
    const bool split = canSplit && rendered && prefixPasses < passes.size() &&
        passes[prefixPasses]->GetName() == "GlobalSDF_Voxelization";
    if (const auto* stats = std::getenv("PRIMAL_P0_STATS"); stats && *stats == '1' && frameCount_ < 8) {
        std::string prefix;
        for (size_t i = 0; i < std::min<size_t>(passes.size(), 7); ++i)
            prefix += " " + passes[i]->GetName();
        PRIMAL_LOG_STREAM(Info, "Render") << "[NaniteSubmit] split=" << split
            << " world=" << UsesWorldSurfaceMaterials() << " batch=" << batch_main_view_ << " page=" << meshlet_page_draw_
            << " opaque=" << gpuDraw.HasOpaqueWorldCoverage() << " prefix=" << prefix;
    }
    if (canSplit && frameCount_ < 6) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[NaniteSubmitP0] enabled=" << reuseNanite << " split=" << split
            << " early_skin=" << separate << " timed=" << CommandGpuTiming::WholeFrameRequested()
            << " reused_skin=" << cachedSkin << " reused_prefix=" << cachedPrefix
            << " reused_main=" << cachedLighting;
    }
    FrameCommand continuation;
    bool prefixEnded = false;
    const auto submitNanite = [&]() -> RHICommandBuffer* {
        cpu_stall_audit::Scope phase("render.nanite_submit");
        if (recorded_nanite_draw_ != main.cmd) return nullptr;
        main_command_timing_.End(*main.cmd);
        prefixEnded = true;
        if (!main.cmd->End()) return nullptr;
        QueueSubmitInfo prefix{};
        prefix.cmdBuffer = main.owned; // Internal fence. Only the last submit signals the frame.
        if (!device_->Submit(prefix)) return nullptr;
        nanite_prefix_ = main.owned;
        if (!BeginMainCommand(continuation, continuation_timing_, reuseNanite ? &spare_lighting_ : nullptr)) return nullptr;
        // Same graphics queue. Preserve the graph's image transitions and
        // order earlier writes, including SSBOs, before downstream accesses.
        continuation.cmd->MemoryBarrier(PipelineStage::AllCommands | PipelineStage::Host,
            PipelineStage::AllCommands, AccessFlag::MemoryRead | AccessFlag::MemoryWrite | AccessFlag::HostWrite,
            AccessFlag::MemoryRead | AccessFlag::MemoryWrite);
        return continuation.cmd;
    };
    const bool executed = split ? renderGraph_->ExecuteChecked(main.cmd, prefixPasses, submitNanite)
                                : renderGraph_->ExecuteChecked(main.cmd);
    auto& finalCommand = split ? continuation : main;
    auto* cmd = finalCommand.cmd;
    const auto cmdHandle = finalCommand.owned;
    if (!executed || !FinishPointCells(pointBuild)) {
        if (nanite_prefix_ != handles::INVALID_COMMAND_BUFFER) {
            if (cmd) {
                cmd->End();
                device_->DestroyCommandBuffer(cmdHandle);
            }
            AbortAfterNaniteSubmit(cbIdx);
        } else {
            if (!prefixEnded) main.cmd->End();
            RejectNaniteRecording(cbIdx);
            device_->DestroyCommandBuffer(main.owned);
            lumencompare::DiscardPending(device_);
        }
        return;
    }
    auto& finalTiming = split ? continuation_timing_ : main_command_timing_;

    CaptureDrawGBuffer(device_, cmd, gpuDraw, scene_snapshot_.get());

    if (depth_history_ && gpuDraw.IsInitialized()) {
        cpu_stall_audit::Scope phase("render.record_depth_history");
        if (depth_history_->StoreCurrentFrameDepth(gpuDraw.GetGBufferDepthSampleable(), cmd, static_cast<u32>(frameCount_))) {
            // Depth copy for frame N landed — cache frame N's view-projection so
            // next frame's TAA can reproject against this depth (the buffer the
            // manager returns for frame N+1 is exactly the one stored here).
            prev_taa_view_proj_ = proj_matrix_ * view_matrix_;
            has_prev_taa_view_proj_ = true;
        }
    }
    if (color_history_ && deferred_module_) {
        cpu_stall_audit::Scope phase("render.record_color_history");
        color_history_->StoreCurrentFrameColor(
            deferred_module_->GetOutputTexture(cbIdx), cmd, static_cast<u32>(frameCount_));
    }

    QueueSubmitInfo submitInfo{};
    submitInfo.cmdBuffer = cmdHandle;
    submitInfo.signalFence = signalFence;
    bool submitted = false;
    {
        cpu_stall_audit::Scope phase("render.end_submit");
        finalTiming.End(*cmd);
        if (!cmd->End()) {
            if (split) {
                device_->DestroyCommandBuffer(cmdHandle);
                AbortAfterNaniteSubmit(cbIdx);
                return;
            }
            DiscardCurrentRecording(cbIdx);
            device_->DestroyCommandBuffer(cmdHandle);
            lumencompare::DiscardPending(device_);
            return;
        }
        submitted = device_->Submit(submitInfo);
        cpuAudit.SubmitResult(submitted);
    }
    {
        if (split && !submitted) {
            device_->DestroyCommandBuffer(cmdHandle);
            AbortAfterNaniteSubmit(cbIdx);
            return;
        }
        // Timestamps were resolved during graph execution. Publish the CPU
        // diagnostics while the GPU runs the tail, before waiting on it.
        if (submitted) AuditGraphTiming(*renderGraph_, frameCount_, "render");
        // Includes the existing completion wait and resource retirement.
        cpu_stall_audit::Scope phase("render.finish_submission");
        if (!FinishOffscreenSubmission(cbIdx, signalFence, cmdHandle, submitted)) return;
    }
    if (skin.pending) {
        skin.pending = false;
        skin_command_timing_.AfterWait(*device_, *skin.cmd, skin.handle, "skin");
    }
    if (split) main_command_timing_.AfterWait(*device_, *main.cmd, main.owned, "nanite");
    finalTiming.AfterWait(*device_, *cmd, cmdHandle, "main");
    if (lumencompare::enabled && std::getenv("LUMEN_COMPARE_CULL_STAGES")) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[DrawCapture] completed_frame=" << frameCount_
            << " slot=" << cbIdx << " command=" << cmdHandle << " fence=" << signalFence
            << " producer_command=" << main.owned;
    }

    const auto& cmdStats = cmd->GetStats();
    stats_.drawCallCount = cmdStats.drawCallCount;
    stats_.gpuFrameTimeMs = cmdStats.commandExecutionTime;
    if (split) {
        stats_.drawCallCount += main.cmd->GetStats().drawCallCount;
        stats_.gpuFrameTimeMs += main.cmd->GetStats().commandExecutionTime;
        if (reuseNanite) {
            if (skin.handle != handles::INVALID_COMMAND_BUFFER)
                RecycleVulkanCommand(std::exchange(skin.handle, handles::INVALID_COMMAND_BUFFER), spare_skin_);
            RecycleVulkanCommand(std::exchange(nanite_prefix_, handles::INVALID_COMMAND_BUFFER), spare_nanite_);
        } else {
            RetireNanitePrefix();
        }
    }
    stats_.passExecutionTimes = renderGraph_->GetPassExecutionTimes();
    stats_.timestampRecordingSequence = renderGraph_->GetTimestampRecordingSequence();
    stats_.timestampResolvedSequence = renderGraph_->GetTimestampResolvedSequence();
    stats_.timestampResultsFresh = renderGraph_->HasFreshTimestampResults();
    stats_.timestampQueryReadOk = renderGraph_->WasTimestampQueryReadSuccessful();
    stats_.timestampQueryReadCpuMs = renderGraph_->GetTimestampQueryReadCpuMs();
    stats_.timestampReadMin = renderGraph_->GetTimestampReadMin();
    stats_.timestampReadMax = renderGraph_->GetTimestampReadMax();
    stats_.timestampPreviousBound = renderGraph_->GetTimestampPreviousBound();

    if (gpuOptimizer_ && stats_.timestampResultsFresh && stats_.timestampQueryReadOk) {
        for (const auto& [passName, timeMs] : stats_.passExecutionTimes) {
            gpuOptimizer_->RecordPassExecutionTime(passName, timeMs);
        }
        gpuOptimizer_->Update(frameCount_, 16.6f / 1000.0f);
    }

    if (split && reuseNanite) RecycleVulkanCommand(cmdHandle, spare_lighting_);
    else device_->DestroyCommandBuffer(cmdHandle);

    frameCount_++;

    // Frame boundary: drain deferred-destroy queue from GPUMesher.
    pcg::GPUMesher::Get().DrainDeferredDestroys();
    scene.ClearTombstonedStreamingMeshes();

    auto endTime = std::chrono::high_resolution_clock::now();
    stats_.cpuFrameTimeMs = std::chrono::duration<double, std::milli>(endTime - startTime).count();
    cpuAudit.ReachedFrameTail();
}

} // namespace prism::graphics

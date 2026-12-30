#include "WorldShadowAtlas.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/Nanite/GPUDrivenDrawPipeline.h"
#include "Graphics/Nanite/MeshletSynthesis.h"
#include "Graphics/RHI/Utils/ShadowUtils.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "Engine/Common/CoreLogStream.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include <numeric>
#include <bit>

namespace prism::graphics {
using namespace rhi;
using namespace rendergraph;
namespace {

struct alignas(16) Page {
    math::m4x4 vp;
    u32 light, entity, face, type;
};
static_assert(sizeof(Page) == 80 && offsetof(Page, light) == 64);
struct DepthUniform { math::m4x4 vp; u32 count[4]; };
static_assert(sizeof(DepthUniform) == 80);
// A 256-byte multiple satisfies Vulkan's required maximum UBO offset alignment.
constexpr u64 kUniformStride = 256;

std::vector<Page> AllocateViews(std::span<const WorldLightRecord> lights, const RenderSceneSnapshot& snapshot, u32 budget) {
    std::vector<Page> pages;
    std::vector<u32> indices;
    for (u32 i = 0; i < lights.size(); ++i) {
        const auto& l = lights[i];
        // Depth pages cannot distinguish the lamp's own shell from a separate
        // blocker. Let the per-instance visibility query handle these emitters.
        if (l.cone_bias.z != 0.f) continue;
        if (l.identity[2] && l.color_intensity.w > 0 && (l.position_range.w <= 0.f || l.position_range.w > .1f) &&
            (l.identity[1] == 1 || (l.identity[1] == 2 && l.direction_outer.w > .001f &&
                                     l.direction_outer.w < .99999f)))
            indices.push_back(i);
    }
    std::stable_sort(indices.begin(), indices.end(), [&](u32 a, u32 b) {
        return lights[a].identity[0] < lights[b].identity[0];
    });
    for (auto i : indices) {
        auto& l = lights[i];
        const u32 count = l.identity[1] == 1 ? 6 : 1;
        if (pages.size() + count > budget) continue;
        const math::v3 pos{l.position_range.x, l.position_range.y, l.position_range.z};
        float farPlane = l.position_range.w;
        if (farPlane <= 0.f) {
            // An unbounded photometric source needs a finite projection.
            // Receivers beyond these conservative instance bounds use BVH.
            for (const auto& inst : snapshot.ActiveInstances())
                farPlane = std::max(farPlane, math::Length(inst.bounds_center - pos) + inst.bounds_radius + .1f);
        }
        if (!(farPlane > .1f) || !std::isfinite(farPlane)) continue;
        utl::vector<RenderView> views;
        if (count == 6) {
            utils::CreatePointShadowViews(pos, farPlane, WorldShadowAtlas::kPageSize, views);
        } else {
            const math::v3 dir{l.direction_outer.x, l.direction_outer.y, l.direction_outer.z};
            if (math::Dot(dir, dir) < 1e-12f) continue;
            views.resize(1);
            utils::CreateSpotShadowView(pos, math::Normalize(dir), l.direction_outer.w, farPlane,
                                        WorldShadowAtlas::kPageSize, views[0]);
        }
        for (u32 face = 0; face < count; ++face)
            pages.push_back({views[face].GetProjectionMatrix() * views[face].GetViewMatrix(),
                             i, l.identity[0], face, l.identity[1]});
    }
    return pages;
}

ResourceHandle UploadBuffer(RHIDeviceBase& d, u64 bytes, BufferType type, const char* name) {
    BufferDesc desc{};
    desc.name = name; desc.size = bytes; desc.type = type;
    desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
    desc.bindFlags = u32(type == BufferType::Constant ? BufferUsageFlags::Uniform : BufferUsageFlags::Storage);
    return d.CreateBuffer(desc);
}

TextureDesc ShadowAtlasDesc() {
    constexpr u32 side = WorldShadowAtlas::kPageSize * WorldShadowAtlas::kColumns;
    TextureDesc desc{};
    desc.name = "WorldLightShadowAtlas";
    desc.size = {side, side, 1};
    desc.format = DataFormat::D32_Float;
    desc.usage = TextureUsage::DepthStencil | TextureUsage::ShaderResource | TextureUsage::CopySource;
    return desc;
}
}

bool WorldShadowAtlas::CreateAtlas(RHIDeviceBase& d, Slot& slot) {
    // Matching keys from the previous texture cannot certify the new depth pages.
    slot.resident_count = 0;
    slot.atlas = d.CreateTexture(ShadowAtlasDesc());
    return slot.atlas != handles::INVALID_RESOURCE;
}

bool WorldShadowAtlas::Prepare(RHIDeviceBase& d, const RenderSceneSnapshot& snapshot,
                               std::span<const WorldLightRecord> lights, u32 index, u32 budget) {
    if (index >= slots_.size()) return false;
    auto& slot = slots_[index];
    if (slot.atlas != handles::INVALID_RESOURCE) return true;
    // An empty selection (e.g. a point light with fewer than six pages) uses BVH.
    if (AllocateViews(lights, snapshot, std::min(budget, kPages)).empty()) return true;
    return CreateAtlas(d, slot);
}

WorldShadowPages WorldShadowAtlas::AddPass(RenderGraph& graph, nanite::GPUDrivenDrawPipeline& draw,
                                            const RenderSceneSnapshot& snapshot,
                                            std::span<const WorldLightRecord> lights, u32 index, u32 budget,
                                            u64 geometryEpoch, u64 geometryDigest) {
    WorldShadowPages result;
    if (index >= slots_.size() || budget == 0 || snapshot.NeedsFullRebuild()) return result;
    auto pages = AllocateViews(lights, snapshot, std::min(budget, kPages));
    if (pages.empty()) return result;
    result.failed = true;
    if (!draw.TryUpdateGeometryData(snapshot)) return result;
    const u32 clusters = snapshot.ActiveClusterCount();
    const u32 batchSize = draw.IsBatchingEnabled() ? draw.GetShadowBatchCapacity() : clusters;
    if (!batchSize) return result;
    auto pipeline = draw.GetShadowDepthPipeline();
    auto layout = draw.GetShadowDepthLayout();
    auto setLayout = draw.GetShadowDepthSetLayout();
    if (!clusters || draw.GetClusterMapEntryCount() != snapshot.GetClusterRefCount() || pipeline == handles::INVALID_PIPELINE ||
        layout == handles::INVALID_PIPELINE_LAYOUT || setLayout == handles::INVALID_DESCRIPTOR_SET_LAYOUT)
        return result;

    auto& d = graph.GetDevice();
    auto& slot = slots_[index];
    std::array<ResourceHandle, 6> sources{draw.GetClusterMapBuffer(), draw.GetGlobalInstanceDataBuffer(),
        draw.GetGlobalMeshletBuffer(), draw.GetGlobalMeshletVerticesBuffer(), draw.GetGlobalMeshletTrianglesBuffer(),
        draw.GetGlobalVertexBuffer()};
    if (std::find(sources.begin(), sources.end(), handles::INVALID_RESOURCE) != sources.end()) return result;
    if (draw.HasWorldMaskedMaterials() && (draw.GetGlobalElementBuffer() == handles::INVALID_RESOURCE ||
        draw.GetMaterialDataBuffer() == handles::INVALID_RESOURCE)) return result;
    if (slot.atlas == handles::INVALID_RESOURCE && !CreateAtlas(d, slot)) return result;
    const auto desc = ShadowAtlasDesc();
    if (slot.views == handles::INVALID_RESOURCE)
        slot.views = UploadBuffer(d, kPages*sizeof(Page), BufferType::Structured, "WorldLightShadowPages");
    if (slot.uniforms == handles::INVALID_RESOURCE)
        slot.uniforms = UploadBuffer(d, kPages*kUniformStride, BufferType::Constant, "WorldLightShadowVPs");
    if (slot.views == handles::INVALID_RESOURCE || slot.uniforms == handles::INVALID_RESOURCE) return result;

    // All snapshot clusters, including casters outside the camera frustum.
    // All pages share a global ID table. The instance base selects a bounded slice.
    if (slot.cluster_count != clusters) {
        auto replacement = UploadBuffer(d, u64(clusters)*sizeof(u32), BufferType::Structured, "WorldLightShadowCasters");
        if (replacement == handles::INVALID_RESOURCE) return result;
        auto* ids = static_cast<u32*>(d.MapBuffer(replacement));
        if (!ids) { d.DestroyBuffer(replacement); return result; }
        std::iota(ids, ids + clusters, 0u);
        d.UnmapBuffer(replacement);
        if (slot.clusters != handles::INVALID_RESOURCE) d.DestroyBuffer(slot.clusters);
        slot.clusters = replacement; slot.cluster_count = clusters;
    }
    auto* viewData = d.MapBuffer(slot.views);
    if (!viewData) return result;
    std::memcpy(viewData, pages.data(), pages.size() * sizeof(Page));
    d.UnmapBuffer(slot.views);
    auto* uniform = static_cast<u8*>(d.MapBuffer(slot.uniforms));
    if (!uniform) return result;
    const u32 surfaceWords = draw.HasWorldSurfaceMaterials()
        ? static_cast<u32>(draw.GetWorldSurfaceBytes() / sizeof(u32)) : 0u;
    for (size_t i=0; i<pages.size(); ++i) {
        const DepthUniform u{pages[i].vp, {clusters, surfaceWords, 0, 0}};
        std::memcpy(uniform + i*kUniformStride, &u, sizeof(u));
    }
    d.UnmapBuffer(slot.uniforms);
    const auto maskTable=draw.HasWorldMaskedMaterials() ? draw.GetMaterialDataBuffer() : handles::INVALID_RESOURCE;
    const char* cacheOption=std::getenv("PRIMAL_VK_SHADOW_PAGE_REUSE");
    // As with cascades, a split recording may be discarded before submission.
    // Repaint its slot instead of publishing unsubmitted pages for reuse.
    const bool split = clusters > batchSize;
    if (split) slot.resident_count = 0;
    const bool cache=!split && d.SupportsDepthAttachmentRectClear() && (!cacheOption || std::strcmp(cacheOption,"0")!=0);
    const bool sameScene=cache && slot.geometry_epoch==geometryEpoch && slot.geometry_digest==geometryDigest &&
                         slot.mask_table==maskTable;
    std::array<PageKey,kPages> keys{};
    u32 dirty=0;
    for (u32 i=0; i<pages.size(); ++i) {
        auto& key=keys[i];
        std::memcpy(key.projection.data(),&pages[i].vp,sizeof(key.projection));
        key.entity=pages[i].entity; key.face=pages[i].face; key.type=pages[i].type;
        if (sameScene && i<slot.resident_count && slot.resident[i]==key) continue;
        dirty |= 1u<<i;
        if (slot.sets[i] == handles::INVALID_DESCRIPTOR_SET) slot.sets[i] = d.CreateDescriptorSet({setLayout});
        if (slot.sets[i] == handles::INVALID_DESCRIPTOR_SET) return result;
        const u32 bindingCount=draw.HasWorldMaskedMaterials() ? 10u : 8u;
        std::array<DescriptorBufferInfo, 10> buffers{};
        buffers[0] = {slot.uniforms, i*kUniformStride, sizeof(DepthUniform)};
        buffers[1] = {slot.clusters, 0, u64(clusters)*sizeof(u32)};
        for (u32 j=0; j<sources.size(); ++j) buffers[2+j] = {sources[j], 0, ~u64(0)};
        buffers[8]={draw.GetGlobalElementBuffer(),0,~u64(0)};
        buffers[9]={draw.GetMaterialDataBuffer(),0,~u64(0)};
        std::array<WriteDescriptorSet, 10> writes{};
        for (u32 j=0; j<bindingCount; ++j) {
            writes[j].dstSet = slot.sets[i]; writes[j].dstBinding = j; writes[j].descriptorCount = 1;
            writes[j].descriptorType = j ? DescriptorType::StorageBuffer : DescriptorType::UniformBuffer;
            writes[j].bufferInfo = &buffers[j];
        }
        d.UpdateDescriptorSets(bindingCount, writes.data());
    }
    result.views = slot.views;
    result.count = u32(pages.size());
    result.depth = slot.atlas;
    result.depth_rg = graph.ImportTexture(desc.name, slot.atlas, desc);
    result.failed = !result.depth_rg.IsValid();
    const bool clearAll=dirty==((1u<<pages.size())-1u);
    if (lumencompare::enabled && lumencompare::Selected("SurfaceCache.WorldLights"))
        PRIMAL_LOG_STREAM(Info,"Render") << "[WorldShadowPages] slot=" << index << " views=" << pages.size()
            << " dirty=" << std::popcount(dirty) << " reused=" << pages.size()-std::popcount(dirty);
    if (!dirty) {
        slot.resident_count=result.count;
        return result;
    }
    struct Data {};
    graph.AddPass<Data>("WorldLightShadowRaster", RGPassType::Graphics, RGPassCategory::Lighting,
        [rg=result.depth_rg,clearAll](Data&, RenderGraphBuilder& builder) {
            RGRenderPassDesc pass{};
            pass.depthStencil.texture = rg;
            pass.depthStencil.depthLoadOp = clearAll ? LoadAction::Clear : LoadAction::Load;
            pass.depthStencil.depthStoreOp = StoreAction::Store;
            builder.DeclareRenderPass(pass);
        },
        [sets=slot.sets, count=result.count, clusters, batchSize, split, pipeline, layout,dirty,clearAll,&slot,keys,geometryEpoch,geometryDigest,maskTable](const Data&, RenderGraphContext& ctx) {
            auto* cmd = ctx.cmdBuffer;
            if (lumencompare::enabled && lumencompare::Selected("WorldLightShadowRaster"))
                PRIMAL_LOG_STREAM(Info, "Render") << "[WorldLightShadowRaster] pages=" << count
                    << " caster_clusters=" << clusters << " pipeline=" << pipeline
                    << " draws_per_page=" << 1 + (clusters - 1) / batchSize;
            cmd->BindGraphicsPipeline(pipeline);
            for (u32 i=0; i<count; ++i) {
                if ((dirty & (1u<<i))==0) continue;
                const u32 x = (i % kColumns)*kPageSize, y = (i / kColumns)*kPageSize;
                if (!clearAll) cmd->ClearDepthAttachmentRect(x,y,kPageSize,kPageSize);
                cmd->SetViewport({{float(x),float(y)},{float(kPageSize),float(kPageSize)},0.f,1.f});
                cmd->SetScissor({{s32(x),s32(y)},{kPageSize,kPageSize}});
                cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout, 0, 1, &sets[i], 0, nullptr);
                for (u32 base = 0; base < clusters;) {
                    const u32 size = std::min(batchSize, clusters - base);
                    cmd->Draw(nanite::kMeshletMaxTriangles*3, 0, size, base);
                    base += size;
                }
            }
            if (split) return;
            slot.resident=keys; slot.resident_count=count;
            slot.geometry_epoch=geometryEpoch; slot.geometry_digest=geometryDigest; slot.mask_table=maskTable;
        });
    return result;
}

void WorldShadowAtlas::Shutdown(RHIDeviceBase& d) {
    for (auto& slot : slots_) {
        for (auto set : slot.sets)
            if (set != handles::INVALID_DESCRIPTOR_SET) d.DestroyDescriptorSet(set);
        for (auto buffer : {slot.views,slot.uniforms,slot.clusters})
            if (buffer != handles::INVALID_RESOURCE) d.DestroyBuffer(buffer);
        if (slot.atlas != handles::INVALID_RESOURCE) d.DestroyTexture(slot.atlas);
        slot = {};
    }
}
} // namespace prism::graphics

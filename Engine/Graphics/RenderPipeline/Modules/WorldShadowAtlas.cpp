#include "WorldShadowAtlas.h"
#include "WorldShadowCull.h"
#include "Graphics/Scene/WorldLightBinding.h"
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

std::vector<Page> AllocateViews(std::span<const WorldLightRecord> lights, const RenderSceneSnapshot& snapshot, u32 budget, bool map) {
    std::vector<Page> pages;
    std::vector<u32> indices;
    for (u32 i = 0; i < lights.size(); ++i) {
        const auto& l = lights[i];
        // The map path excludes the point lamp's own entity from all six
        // faces. The original all-cluster path must still use BVH for it.
        if (l.cone_bias.z != 0.f &&
            (!map || l.identity[1] != 1u || world_shadow::HasCoincidentEmitter(lights, i))) continue;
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

struct PageDraw {
    u32 first{}, count{}, casters{}, opaqueStart{};
    std::array<world_shadow::ShadowArgs, 2> commands{};
};

struct CasterStreams {
    std::array<std::vector<u32>, WorldShadowAtlas::kPages> ids;
    std::array<PageDraw, WorldShadowAtlas::kPages> draws{};
    u32 words{}, skipped{};
    bool culled{};

    bool Build(const nanite::GPUDrivenDrawPipeline& draw, const RenderSceneSnapshot& snapshot,
               std::span<const WorldLightRecord> lights, std::span<const Page> pages, bool splitOpaque) {
        const auto meshlets = draw.GetShadowMeshlets();
        const auto indices = draw.GetInstanceMeshletBases();
        const auto active = snapshot.ActiveInstances();
        // VisitCasters preserves cluster order. Split at most once per face:
        // the opaque suffix (often a skinned character) needs neither vertex
        // UVs nor a coverage fragment shader. Unknown materials stay masked.
        u32 firstOpaque = snapshot.ActiveClusterCount();
        if (splitOpaque) {
            for (auto it = active.rbegin(); it != active.rend(); ++it) {
                if (!draw.HasOpaqueMaterialCoverage(it->material_id)) break;
                firstOpaque = it->cluster_start;
            }
        }
        const bool canCull = !ForceWorldShadowRedraw() && !meshlets.empty() &&
            !std::getenv("PRIMAL_SHADOW_NO_CULL");
        const bool dag = draw.HasDagGeometry() && (draw.IsShadowDagTraversalEnabled() || draw.IsDagStreaming()) && canCull;
        // AllocateViews emits a complete cube or a single spot, consecutively.
        // Reject whole instances first, then transform a meshlet only once
        // before distributing it to every intersecting face in stable order.
        constexpr u32 maxWords = (128u << 20) / sizeof(u32);
        for (u32 base = 0; base < pages.size();) {
            const auto& page = pages[base];
            const auto& light = lights[page.light];
            const bool ownsMesh = light.cone_bias.z != 0.f;
            if (ownsMesh) {
                for (const auto& inst : active)
                    if (inst.entity_id == page.entity) skipped += inst.cluster_count;
            }
            const u32 faces = page.type == 1u ? 6u : 1u;
            const bool cull = canCull && faces == 6u;
            culled |= cull;
            const auto volume = world_shadow::PointVolume::ForLight(
                light.position_range, light.cone_bias.y, WorldShadowAtlas::kPageSize);
            u32 cursor = words;
            if (!world_shadow::VisitCasters(active, indices, meshlets, snapshot.ActiveClusterCount(),
                    cull ? &volume : nullptr, ownsMesh, page.entity, [&](u32 owner, u32 meshlet, u32 mask) {
                while (mask) {
                    const u32 i = base + std::countr_zero(mask);
                    mask &= mask - 1;
                    auto& entries = ids[i];
                    entries.push_back(owner);
                    entries.push_back(meshlet);
                    constexpr u32 added = 1;
                    if (added > maxWords - words) return false;
                    words += added;
                    if (active[owner].cluster_start < firstOpaque) draws[i].opaqueStart = u32(entries.size() / 2);
                    ++draws[i].casters;
                }
                return true;
            }, [&](u32 owner) { return dag && draw.IsDagInstance(owner); })) return false;
            if (dag) {
                const auto origin = volume.origin;
                const auto cosHalf = light.direction_outer.w;
                const f32 projY = faces == 6 ? 1.f : cosHalf / std::sqrt(1.f - cosHalf*cosHalf);
                for (u32 i = base; i < base + faces; ++i) {
                    auto& entries = ids[i];
                    std::vector<u32> cut;
                    draw.CullPerspectiveShadowClusters(snapshot, pages[i].vp, origin, projY,
                        WorldShadowAtlas::kPageSize, ownsMesh ? page.entity : ~0u, cut);
                    const auto added = static_cast<u32>(cut.size()/2);
                    if (added > maxWords - words) return false;
                    words += added;
                    draws[i].casters += added;
                    // Reinsert DAG owners before the existing unmasked suffix.
                    std::vector<u32> masked;
                    for (std::size_t j = 0; j < cut.size(); j += 2) {
                        if (active[cut[j]].cluster_start >= firstOpaque) continue;
                        masked.push_back(cut[j]);
                        masked.push_back(cut[j+1]);
                    }
                    entries.insert(entries.begin() + 2*draws[i].opaqueStart, masked.begin(), masked.end());
                    draws[i].opaqueStart += static_cast<u32>(masked.size()/2);
                    for (std::size_t j = 0; j < cut.size(); j += 2) {
                        if (active[cut[j]].cluster_start < firstOpaque) continue;
                        entries.push_back(cut[j]);
                        entries.push_back(cut[j+1]);
                    }
                }
            }
            // The unculled reference can share its entire stream across faces.
            for (u32 face = 0; face < faces; ++face) {
                const auto i = base + face;
                if (!cull && !dag && face) {
                    draws[i] = draws[base];
                } else {
                    draws[i].first = cursor;
                    draws[i].count = u32(ids[i].size() / 2);
                    cursor += draws[i].count;
                    const auto entries = std::span(ids[i]);
                    const auto split = 2 * draws[i].opaqueStart;
                    draws[i].commands[0] = world_shadow::BucketCasters(entries.first(split), meshlets, draw.IsShadowDrawBucketsEnabled());
                    draws[i].commands[1] = world_shadow::BucketCasters(entries.subspan(split), meshlets, draw.IsShadowDrawBucketsEnabled());
                }
            }
            base += faces;
        }
        return true;
    }
};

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
    if (AllocateViews(lights, snapshot, std::min(budget, kPages), WantsWorldShadowMap(d.GetPlatform())).empty()) return true;
    return CreateAtlas(d, slot);
}

WorldShadowPages WorldShadowAtlas::AddPass(RenderGraph& graph, nanite::GPUDrivenDrawPipeline& draw,
                                            const RenderSceneSnapshot& snapshot,
                                            std::span<const WorldLightRecord> lights, u32 index, u32 budget,
                                            u64 geometryEpoch, u64 geometryDigest) {
    WorldShadowPages result;
    if (index >= slots_.size() || budget == 0 || snapshot.NeedsFullRebuild()) return result;
    auto& d = graph.GetDevice();
    const bool map = WantsWorldShadowMap(d.GetPlatform());
    auto pages = AllocateViews(lights, snapshot, std::min(budget, kPages), map);
    if (pages.empty()) return result;
    result.failed = true;
    if (!draw.TryUpdateGeometryData(snapshot)) return result;
    const u32 clusters = snapshot.ActiveClusterCount();
    const u32 batchSize = draw.IsBatchingEnabled() ? draw.GetShadowBatchCapacity() : clusters;
    if (!batchSize) return result;
    const u32 vertices = nanite::kMeshletMaxTriangles * 3;
    auto pipeline = draw.GetShadowDepthPipeline();
    auto layout = draw.GetShadowDepthLayout();
    auto setLayout = draw.GetShadowDepthSetLayout();
    if (!clusters || draw.GetClusterMapEntryCount() != snapshot.GetClusterRefCount() || pipeline == handles::INVALID_PIPELINE ||
        layout == handles::INVALID_PIPELINE_LAYOUT || setLayout == handles::INVALID_DESCRIPTOR_SET_LAYOUT)
        return result;

    auto& slot = slots_[index];
    std::array<ResourceHandle, 5> sources{draw.GetGlobalInstanceDataBuffer(),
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

    auto opaque = draw.GetOpaqueShadowPipeline();
    const bool useStreams = map || (draw.HasDagGeometry() && (draw.IsShadowDagTraversalEnabled() || draw.IsDagStreaming()));
    const bool splitOpaque = useStreams && draw.HasWorldMaskedMaterials() &&
        opaque != handles::INVALID_PIPELINE && !std::getenv("PRIMAL_SHADOW_FORCE_MASKED");
    CasterStreams streams;
    if (useStreams) {
        if (!streams.Build(draw, snapshot, lights, pages, splitOpaque)) return result;
    } else {
        streams.words = clusters;
        streams.draws.fill({0, clusters, clusters, clusters});
    }
    // All pages in a completed physical frame slot share one immutable
    // upload. firstInstance selects that page's slice, including later batches.
    // An empty atlas still needs a valid descriptor and a depth clear.
    const u32 words = std::max(1u, streams.words);
    const bool grow = slot.cluster_capacity < words;
    {
        const u32 capacity = grow ? (map ? std::bit_ceil(words) : words) : slot.cluster_capacity;
        const auto buffer = grow ? UploadBuffer(d, u64(capacity) * 2 * sizeof(u32),
            BufferType::Structured, "WorldLightShadowCasters") : slot.clusters;
        if (buffer == handles::INVALID_RESOURCE) return result;
        auto* ids = static_cast<u32*>(d.MapBuffer(buffer));
        if (!ids) { if (grow) d.DestroyBuffer(buffer); return result; }
        if (useStreams) {
            for (u32 i = 0; i < pages.size(); ++i)
                if (!streams.ids[i].empty())
                    std::copy(streams.ids[i].begin(), streams.ids[i].end(), ids + 2 * streams.draws[i].first);
        } else {
            auto* first = ids;
            const auto bases = draw.GetInstanceMeshletBases();
            const auto active = snapshot.ActiveInstances();
            for (u32 owner = 0; owner < active.size(); ++owner) {
                for (u32 j = 0; j < active[owner].cluster_count; ++j) {
                    *ids++ = owner;
                    *ids++ = bases[owner] + j;
                }
            }
            auto args = world_shadow::BucketCasters({first, static_cast<std::size_t>(2ull * clusters)},
                                                     draw.GetShadowMeshlets(), draw.IsShadowDrawBucketsEnabled());
            for (auto& range : streams.draws) range.commands[0] = args;
        }
        d.UnmapBuffer(buffer);
        if (grow) {
            if (slot.clusters != handles::INVALID_RESOURCE) d.DestroyBuffer(slot.clusters);
            slot.clusters = buffer;
            slot.cluster_capacity = capacity;
        }
        slot.identity_stream = !useStreams && !draw.IsShadowDrawBucketsEnabled();
    }
    if (map && ((map_frames_++ % 60 == 0) || std::getenv("PRIMAL_VK_SHADOW_CULL_STATS"))) {
        u64 candidates = 0, segments = 0, draws = 0, opaqueSegments = 0;
        std::string faces;
        for (u32 i = 0; i < pages.size(); ++i) {
            const auto& page = streams.draws[i];
            candidates += page.casters;
            segments += page.count;
            opaqueSegments += page.count - page.opaqueStart;
            for (auto n : {page.opaqueStart, page.count - page.opaqueStart})
                draws += n ? 1 + (n - 1) / batchSize : 0;
            if (i) faces += ',';
            faces += std::to_string(page.casters);
        }
        PRIMAL_LOG_STREAM(Info, "Render") << "[WorldShadowCull] pages=" << pages.size()
            << " clusters=" << clusters << " emitter_skipped=" << streams.skipped
            << " frustum=" << streams.culled << " candidates=" << candidates
            << " segments=" << segments << " draws=" << draws << " slots=" << vertices * segments
            << " faces=" << faces << " opaque_suffix=" << opaqueSegments;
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
        const DepthUniform u{pages[i].vp, {streams.draws[i].count, surfaceWords, 0, 0}};
        std::memcpy(uniform + i*kUniformStride, &u, sizeof(u));
    }
    d.UnmapBuffer(slot.uniforms);
    const auto maskTable=draw.HasWorldMaskedMaterials() ? draw.GetMaterialDataBuffer() : handles::INVALID_RESOURCE;
    const char* cacheOption=std::getenv("PRIMAL_VK_SHADOW_PAGE_REUSE");
    // As with cascades, a split recording may be discarded before submission.
    // Repaint its slot instead of publishing unsubmitted pages for reuse.
    // A culled list also depends on light range and emitter ownership.
    // Never publish these pages as reusable full-scene depth.
    const bool noReuse = map || clusters > batchSize;
    if (noReuse) slot.resident_count = 0;
    const bool cache=!noReuse && d.SupportsDepthAttachmentRectClear() && (!cacheOption || std::strcmp(cacheOption,"0")!=0);
    const bool sameScene=cache && slot.geometry_epoch==geometryEpoch && slot.geometry_digest==geometryDigest &&
                         slot.mask_table==maskTable;
    std::array<PageKey,kPages> keys{};
    u32 dirty=0;
    for (u32 i=0; i<pages.size(); ++i) {
        auto& key=keys[i];
        std::memcpy(key.projection.data(),&pages[i].vp,sizeof(key.projection));
        key.lodConfigKey = draw.GetShadowDagConfigKey(~0u);
        key.lodConfigKey ^= draw.PublishedDagCut() * 0x9e3779b97f4a7c15ull;
        key.entity=pages[i].entity; key.face=pages[i].face; key.type=pages[i].type;
        if (sameScene && i<slot.resident_count && slot.resident[i]==key) continue;
        dirty |= 1u<<i;
        if (slot.sets[i] == handles::INVALID_DESCRIPTOR_SET) slot.sets[i] = d.CreateDescriptorSet({setLayout});
        if (slot.sets[i] == handles::INVALID_DESCRIPTOR_SET) return result;
        const u32 bindingCount=draw.HasWorldMaskedMaterials() ? 10u : 8u;
        std::array<DescriptorBufferInfo, 10> buffers{};
        buffers[0] = {slot.uniforms, i*kUniformStride, sizeof(DepthUniform)};
        buffers[1] = {slot.clusters, 0, u64(words)*2*sizeof(u32)};
        for (u32 j=0; j<sources.size(); ++j) buffers[3+j] = {sources[j], 0, ~u64(0)};
        buffers[8]={draw.GetGlobalElementBuffer(),0,~u64(0)};
        buffers[9]={draw.GetMaterialDataBuffer(),0,~u64(0)};
        std::array<WriteDescriptorSet, 10> writes{};
        for (u32 j=0; j<bindingCount; ++j) {
            writes[j].dstSet = slot.sets[i]; writes[j].dstBinding = j; writes[j].descriptorCount = 1;
            writes[j].descriptorType = j ? DescriptorType::StorageBuffer : DescriptorType::UniformBuffer;
            writes[j].bufferInfo = &buffers[j];
        }
        std::move(writes.begin()+3, writes.begin()+bindingCount, writes.begin()+2);
        d.UpdateDescriptorSets(bindingCount-1, writes.data());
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
        [sets=slot.sets, count=result.count, ranges=streams.draws, batchSize, noReuse, map,
         pipeline, opaque, layout, dirty, clearAll, &slot, keys, geometryEpoch, geometryDigest, maskTable](const Data&, RenderGraphContext& ctx) {
            auto* cmd = ctx.cmdBuffer;
            if (!map && lumencompare::enabled && lumencompare::Selected("WorldLightShadowRaster"))
                PRIMAL_LOG_STREAM(Info, "Render") << "[WorldLightShadowRaster] pages=" << count
                    << " caster_clusters=" << ranges[0].casters << " pipeline=" << pipeline
                    << " draws_per_page=" << (ranges[0].count ? 1 + (ranges[0].count - 1) / batchSize : 0);
            for (u32 i=0; i<count; ++i) {
                if ((dirty & (1u<<i))==0) continue;
                const u32 x = (i % kColumns)*kPageSize, y = (i / kColumns)*kPageSize;
                if (!clearAll) cmd->ClearDepthAttachmentRect(x,y,kPageSize,kPageSize);
                cmd->SetViewport({{float(x),float(y)},{float(kPageSize),float(kPageSize)},0.f,1.f});
                cmd->SetScissor({{s32(x),s32(y)},{kPageSize,kPageSize}});
                const auto& range = ranges[i];
                if (!range.count) continue;
                // Vulkan resolves the descriptor layout from the bound pipeline.
                // Each page needs its own set even when its first PSO is unchanged.
                auto bound = handles::INVALID_PIPELINE;
                for (u32 side = 0; side < 2; ++side) {
                    const auto offset = range.first + (side ? range.opaqueStart : 0u);
                    const auto next = side ? opaque : pipeline;
                    for (u32 b = 0; b < 5; ++b) {
                        const auto* args = range.commands[side].data() + 4*b;
                        if (!args[1]) continue;
                        if (bound != next) {
                            cmd->BindGraphicsPipeline(next);
                            cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout, 0, 1, &sets[i], 0, nullptr);
                            bound = next;
                        }
                        for (u32 base = 0; base < args[1];) {
                            const auto size = std::min(batchSize, args[1] - base);
                            cmd->Draw(args[0], 0, size, offset + args[3] + base);
                            base += size;
                        }
                    }
                }
            }
            if (noReuse) return;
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

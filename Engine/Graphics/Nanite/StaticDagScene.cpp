#include "StaticDagScene.h"
#include "StaticDagFile.h"
#include "StaticDagPages.h"
#include "../RenderMesh.h"
#include "../RHI/Core/RHIDevice.h"
#include "../../Content/ContentToEngine.h"
#include "Engine/Common/CoreLogStream.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <cstring>

namespace prism::graphics::nanite {
namespace {
using Row = std::array<u32,4>;
using File = StaticDagFile;
constexpr u32 kInvalid = ~0u;
constexpr u32 kLeaf = 1u << 31;
constexpr u32 kIndex = 0x00ffffffu;
constexpr u32 kChildRows = 3;
constexpr float kTerminal = std::numeric_limits<float>::max();

u32 Bits(float x) { return std::bit_cast<u32>(x); }
float Outward(double x) {
    return std::bit_cast<float>(std::min(Bits(float(x)) + 1u, Bits(kTerminal)));
}
struct Box {
    float lo[3]{kTerminal,kTerminal,kTerminal}, hi[3]{-kTerminal,-kTerminal,-kTerminal};
    void Add(const float* p) {
        for (int k=0;k<3;++k) {
            lo[k] = std::min(lo[k],p[k]);
            hi[k] = std::max(hi[k],p[k]);
        }
    }
    void Merge(const Box& b) { Add(b.lo); Add(b.hi); }
    void Center(float* center, float* extent) const {
        for (int k=0;k<3;++k) {
            center[k] = float((double(lo[k])+hi[k])*.5);
            extent[k] = Outward(std::max(double(center[k])-lo[k],double(hi[k])-center[k]));
        }
    }
};

// Lossless leaves occupy the first slot in their original span. Coarser
// clusters use unused slots of the SAME instance. BVH ordering never decides
// the raster order. The ID written by compaction addresses the appended map.
struct Builder {
    std::vector<Row> rows{{}}, tasks;
    std::vector<Box> boxes;
    u32 leaves{}, locked{}, nodes{}, groups{};

    void AddGeometry(const File& file, const rhi::RHIMeshAsset& mesh, u32 owner, u32 start, u32 count,
                     utl::vector<rhi::RHIMeshlet>& headers, utl::vector<u32>& vertices,
                     utl::vector<u8>& triangles, utl::vector<ClusterMapEntry>& map) {
        const auto& first = headers[map[start].globalMeshletIndex];
        const u32 posBase = vertices[first.vertex_offset] - mesh.meshlet_vertices[mesh.meshlets[0].vertex_offset];
        const u32 firstVertex = file.payload.empty() ? u32(vertices.size()) : 0;
        const u32 firstTriangle = file.payload.empty() ? u32(triangles.size()) : 0;
        if (file.payload.empty()) {
            for (auto v : file.vertices) vertices.push_back(posBase+v);
            for (auto t : file.triangles) triangles.push_back(t);
        }
        std::vector<u8> assigned(count), pin(file.groups.size());
        for (const auto& c : file.clusters) {
            if (c.refined_group_id != kInvalid) continue;
            ++leaves;
            assigned[c.material_slot]=1;
            // The same-frame D32 producer uses the original large meshlets.
            // Never simplify away a contributing triangle or any of its ancestors.
            for (u32 i=c.material_slot;i<std::min(count,c.material_slot+3);++i)
                if (std::bit_cast<float>(headers[map[start+i].globalMeshletIndex].padding)>2.f)
                    pin[c.group_id]=1;
        }
        // The loader proves that groups are topological, with all refined
        // groups emitted before any parent referring to them.
        for (const auto& c : file.clusters)
            if (c.refined_group_id!=kInvalid && pin[c.refined_group_id]) pin[c.group_id]=1;
        const u32 groupBase = u32(rows.size());
        for (u32 i=0;i<file.groups.size();++i) {
            const auto& g=file.groups[i];
            rows.push_back({Bits(g.lod_center[0]),Bits(g.lod_center[1]),Bits(g.lod_center[2]),Bits(g.lod_radius)});
            rows.push_back({Bits(pin[i]?kTerminal:g.simplified_error),0,0,0});
            locked+=pin[i];
        }
        const u32 refBase=u32(rows.size());
        const u32 linkBase=refBase+u32(file.clusters.size());
        rows.resize(linkBase+file.clusters.size());
        boxes.clear();
        boxes.resize(file.clusters.size());
        u32 spare=0;
        for (u32 i=0;i<file.clusters.size();++i) {
            const auto& c=file.clusters[i];
            u32 slot=c.material_slot;
            if (c.refined_group_id!=kInvalid) {
                while (assigned[spare]) ++spare;
                slot=spare++;
            }
            const u32 index=u32(headers.size());
            const u32 draw=u32(map.size());
            rows[refBase+i]={start+slot,index,draw,linkBase+i};
            rows[linkBase+i]={groupBase+2*c.group_id,
                c.refined_group_id==kInvalid?kInvalid:groupBase+2*c.refined_group_id,0,0};
            rhi::RHIMeshlet h{};
            h.vertex_offset=firstVertex+c.vertex_offset;
            h.triangle_offset=firstTriangle+c.triangle_offset;
            h.vertex_count=c.vertex_count;
            h.triangle_count=c.triangle_count;
            h.cone_cutoff=1;
            // Refit from the exact positions that the vertex shader will read.
            // A stale or rounded-inward exported bounding box cannot reject a draw.
            const auto point=[&](u32 j) {
                std::array<float,3> p;
                const auto v=file.vertices[c.vertex_offset+j];
                std::memcpy(p.data(),mesh.position_buffer.data()+12ull*v,12);
                return p;
            };
            auto& box=boxes[i];
            for (u32 j=0;j<h.vertex_count;++j) box.Add(point(j).data());
            float extent[3];
            box.Center(h.center,extent);
            // These headers are private to the main DAG draw. Cone culling
            // is disabled. Keep the outward-rounded half extents next to
            // the sphere so expansion needs no second geometry fetch.
            std::copy_n(extent, 3, h.cone_apex);
            double squared=0;
            for (u32 j=0;j<h.vertex_count;++j) {
                const auto p=point(j);
                double r=0;
                for (int k=0;k<3;++k) {
                    double dx=double(p[k])-h.center[k];
                    r+=dx*dx;
                }
                squared=std::max(squared,r);
            }
            h.radius=Outward(std::sqrt(squared));
            h.padding=Bits(h.radius);
            headers.push_back(h);
            map.push_back({index,owner,map[start].materialID,0u});
        }
        ThreadBvh(file,refBase,start,count);
        nodes+=u32(file.nodes.size());
        groups+=u32(file.groups.size());
    }

    // Partition the walk into disjoint subtrees with up to eight leaf
    // ranges each. Prepend their ancestor tests: an early miss on the path
    // from the root skips the entire task. Only bounds are duplicated.
    // Each candidate has exactly one writer, even across batch splits.
    void ThreadBvh(const File& file,u32 refBase,u32 start,u32 count) {
        std::vector<Box> bounds(file.nodes.size());
        std::vector<u32> weights(file.nodes.size());
        auto fit=[&](auto& self, u32 ref)->Box {
            Box result;
            const u32 id=ref&kIndex;
            if (ref&kLeaf) {
                for (u32 j=0;j<((ref>>24)&127u);++j) result.Merge(boxes[id+j]);
            } else {
                for (const auto& c:file.nodes[id].children) {
                    if (c.child_ref==kInvalid) continue;
                    result.Merge(self(self,c.child_ref));
                    weights[id]+=(c.child_ref&kLeaf)?1:weights[c.child_ref];
                }
                bounds[id]=result;
            }
            return result;
        };
        fit(fit,0);
        auto append=[&](auto& self,u32 ref)->void {
            const u32 pc=u32(rows.size()), id=ref&kIndex;
            rows.resize(pc+kChildRows);
            const u32 n=(ref&kLeaf)?((ref>>24)&127u):0;
            const auto box=n?fit(fit,ref):bounds[id];
            if (!n)
                for (const auto& c:file.nodes[id].children)
                    if (c.child_ref!=kInvalid) self(self,c.child_ref);
            float center[3],extent[3];
            box.Center(center,extent);
            rows[pc]={Bits(center[0]),Bits(center[1]),Bits(center[2]),u32(rows.size())};
            rows[pc+1]={Bits(extent[0]),Bits(extent[1]),Bits(extent[2]),n};
            rows[pc+2]={n?refBase+id:0,0,0,0};
        };
        std::vector<u32> ancestors;
        auto partition=[&](auto& self,u32 ref)->void {
            if (!(ref&kLeaf) && weights[ref]>8) {
                ancestors.push_back(ref);
                for (const auto& c:file.nodes[ref].children)
                    if (c.child_ref!=kInvalid) self(self,c.child_ref);
                ancestors.pop_back();
                return;
            }
            const u32 pc=u32(rows.size());
            const u32 subtree=pc+u32(ancestors.size())*kChildRows;
            rows.resize(subtree);
            append(append,ref);
            u32 at=pc;
            for (const auto ancestor:ancestors) {
                float center[3],extent[3];
                bounds[ancestor].Center(center,extent);
                rows[at]={Bits(center[0]),Bits(center[1]),Bits(center[2]),u32(rows.size())};
                rows[at+1]={Bits(extent[0]),Bits(extent[1]),Bits(extent[2]),0};
                at+=kChildRows;
            }
            tasks.push_back({pc,u32(rows.size()),start,count});
        };
        partition(partition,0);
    }
};
} // namespace

void StaticDagScene::Build(rhi::RHIDeviceBase& device,const char* directory,
                           std::span<const InstanceData> instances, utl::vector<rhi::RHIMeshlet>& headers,
                           utl::vector<u32>& vertices,utl::vector<u8>& triangles,utl::vector<ClusterMapEntry>& map) {
    if (!directory || !*directory || device.GetPlatform()!=rhi::RHIPlatform::Vulkan) return;
    Builder data;
    const auto oldHeaders=headers.size(), oldVertices=vertices.size(), oldTriangles=triangles.size(), oldMap=map.size();
    eligible.assign(instances.size(),0);
    const char* streaming = std::getenv("PRIMAL_DAG_STREAMING");
    if (streaming && !std::strcmp(streaming, "1")) {
        const auto* mb = std::getenv("PRIMAL_DAG_STREAM_BUDGET_MB");
        const long budget = mb ? std::strtol(mb, nullptr, 10) : 20;
        if (budget > 0 && budget <= 4096) pages = std::make_shared<StaticDagPages>(u64(budget) << 20);
    }
    u32 loaded=0;
    if (const auto* value=std::getenv("PRIMAL_NANITE_DAG_PIXEL_ERROR")) {
        char* end=nullptr;
        float f=std::strtof(value,&end);
        if (end!=value && !*end && f>0 && f<=16) pixelError=f;
    }
    for (u32 i=0;i<instances.size();++i) {
        const auto& instance=instances[i];
        const auto start=instance.cluster_start, count=instance.cluster_count;
        if (!count || start>=oldMap || count>oldMap-start) continue;
        // A missing pose in a snapshot does not make a skinned mesh rigid.
        // This matches MergedGeometryKey even during animation startup.
        const auto* renderMesh = RenderMesh::GetByEntityId(instance.entity_id);
        if (renderMesh && renderMesh->HasSkinning()) continue;
        const auto asset=content::acquire_rhi_mesh_asset(content::get_rhi_mesh_id(instance.geometry_id));
        if (!asset || asset->meshlets.size()!=count || asset->meshlet_vertices.empty()) continue;
        File file;
        if (!file.Load(directory,*asset,bool(pages))) continue;
        if (map.size()+file.clusters.size() > (1u<<24) ||
            vertices.size()+file.vertices.size()>UINT32_MAX ||
            triangles.size()+file.triangles.size()>UINT32_MAX-6ull) continue;
        // Merged geometry is contiguous in local meshlet order. Reject any
        // remapped view that cannot use the sidecar's original-position IDs.
        const auto first=map[start].globalMeshletIndex;
        if (first>=oldHeaders || count>oldHeaders-first || !asset->meshlets[0].vertex_count ||
            asset->meshlets[0].vertex_offset>=asset->meshlet_vertices.size()) continue;
        bool consistent=true;
        for(u32 j=0;j<count;++j)
            if(map[start+j].globalMeshletIndex!=first+j || map[start+j].instanceIndex!=i) consistent=false;
        if (!consistent) continue;
        while (triangles.size()%4) triangles.push_back(0);
        if (pages) {
            const u32 base = vertices[headers[first].vertex_offset] - asset->meshlet_vertices[asset->meshlets[0].vertex_offset];
            pages->Add(file, i, base, u32(headers.size()), instance);
        }
        data.AddGeometry(file,*asset,i,start,count,headers,vertices,triangles,map);
        eligible[i]=!pages;
        ++loaded;
    }
    if (data.tasks.empty()) { eligible.clear(); pages.reset(); return; }
    if (pages) {
        pages->firstIndex = u32(vertices.size());
        pages->firstByte = u32(triangles.size());
        // PDG1 stores 32-bit vertex indices and byte triangle corners.
        // Partition one payload budget and keep both GPU offsets aligned.
        reservedIndices = u32(std::min({pages->bytes / 16 * 3, pages->totalIndices, u64(UINT32_MAX - vertices.size())}));
        reservedBytes = u32(std::min({pages->bytes / 16 * 4, pages->totalBytes, u64(UINT32_MAX - 3 - triangles.size())})) & ~3u;
    }
    const auto offset=u32(data.rows.size());
    data.rows[0]={u32(data.tasks.size()),Bits(pixelError),offset,0};
    data.rows.insert(data.rows.end(),data.tasks.begin(),data.tasks.end());
    rhi::BufferDesc desc{};
    desc.name="StaticDagHierarchy";
    desc.size=data.rows.size()*sizeof(Row);
    desc.type=rhi::BufferType::Structured;
    desc.memoryUsage=desc.usage=rhi::GPUMemoryUsage::Dynamic;
    desc.bindFlags=u32(rhi::BufferUsageFlags::Storage);
    hierarchy=device.CreateBuffer(desc);
    if (!UploadGeometryBuffer(device,hierarchy,data.rows.data(),desc.size,desc.size)) {
        headers.resize(oldHeaders);
        vertices.resize(oldVertices);
        triangles.resize(oldTriangles);
        map.resize(oldMap);
        Release(device);
        return;
    }
    tasks=u32(data.tasks.size());
    meshlets=u32(headers.size());
    originals=u32(oldHeaders);
    PRIMAL_LOG_STREAM(Info,"Render") << "[StaticDag] owners=" << loaded << " leaves=" << data.leaves
        << " clusters=" << meshlets-originals << " groups=" << data.groups << " locked=" << data.locked
        << " nodes=" << data.nodes << " tasks=" << tasks << " error_px=" << pixelError;
}

bool StaticDagScene::Publish(rhi::RHIDeviceBase& device, std::span<const InstanceData> instances,
                             const math::m4x4& view, rhi::ResourceHandle headers, rhi::ResourceHandle indices,
                             rhi::ResourceHandle triangles, u64 frame) {
    using Clock = std::chrono::steady_clock;
    auto& pool = *pages;
    // Transient actors (e.g. an expiring light) only change the active
    // tail. Check the actual owners, never the transient count.
    for (const auto& page : pool.pages) {
        if (page.owner >= instances.size() || instances[page.owner].entity_id != page.entity ||
            instances[page.owner].geometry_id != page.geometry) {
            std::fill(eligible.begin(),eligible.end(),0);
            pool.valid=false;
            pool.active.clear();
            pool.layout={};
            return true;
        }
    }
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::milliseconds(24);
    std::array<float,6> camera{};
    float delta=0, rotation=0;
    for (u32 i=0;i<3;++i) {
        camera[i]=math::elem(view,3,i);
        camera[i+3]=math::elem(view,i,2);
        delta += std::abs(camera[i]-pool.anchor[i]);
        rotation += std::abs(camera[i+3]-pool.anchor[i+3]);
    }
    // Keep a stable cut across sub-pixel jitter and small pose changes.
    if (pool.valid && delta < 1.f && rotation < .25f) return true;
    std::vector<std::pair<float,u32>> order;
    for (u32 i=0;i<pool.pages.size();++i) {
        const auto& owner=instances[pool.pages[i].owner];
        const auto& c=owner.bounds_center;
        const auto axis=[&](u32 j) {
            return math::elem(view,0,j)*c.x + math::elem(view,1,j)*c.y + math::elem(view,2,j)*c.z + camera[j];
        };
        const float z=axis(2);
        const float score=std::abs(axis(0))+std::abs(axis(1))+std::abs(z)+
                          4.f*std::max(0.f,z-owner.bounds_radius);
        order.emplace_back(score,i);
    }
    std::sort(order.begin(),order.end());
    StaticDagPages::Cut request;
    for (const auto& entry : order) {
        const auto& p=pool.pages[entry.second];
        if (p.indices > reservedIndices-request.indexCount || p.bytes > reservedBytes-request.byteCount) continue;
        request.owners.push_back(entry.second);
        request.indexCount+=p.indices;
        request.byteCount+=p.bytes;
    }
    std::sort(request.owners.begin(),request.owners.end());
    if (request.owners==pool.active) {
        pool.anchor=camera;
        pool.valid=true;
        return true;
    }
    // Keep at most one read batch in flight. Avoid blocking on
    // destruction of its future and never publish a superseded camera cut.
    auto late=[&]() {
        PRIMAL_LOG_STREAM(Warn,"Render") << "[DagCut] frame=" << frame << " ready=false generation=" << generation;
        return true;
    };
    if (pool.pending.valid()) {
        if (pool.pending.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return late();
        (void)pool.pending.get();
    }
    DagResidentLayout next;
    next.pinned={pool.firstIndex,pool.firstByte,0};
    next.capacity={pool.firstIndex+reservedIndices,pool.firstByte+reservedBytes,0};
    next.live={pool.firstIndex+request.indexCount,pool.firstByte+request.byteCount,0};
    next.meshes.resize(pool.pages.size());
    std::vector<u8> dirty(pool.pages.size());
    std::vector<StaticDagPages::Page> reads;
    request.indexCount=request.byteCount=0;
    for (auto i : request.owners) {
        const auto& page=pool.pages[i];
        if (eligible[page.owner]) {
            next.meshes[i]=pool.layout.meshes[i];
            continue;
        }
        dirty[i]=1;
        next.meshes[i].count={page.indices,page.bytes,0};
        request.patches.push_back({i,{request.indexCount,request.byteCount,0}});
        request.indexCount+=page.indices;
        request.byteCount+=page.bytes;
        reads.push_back(page);
    }
    const bool compact=!PlaceDagPatches(next,request.patches,dirty);
    pool.pending=std::async(std::launch::async,StaticDagPages::Read,std::move(reads),std::move(request));
    if (pool.pending.wait_until(deadline)!=std::future_status::ready) return late();
    auto cut=pool.pending.get();
    if (cut.owners.empty()) return late();
    const auto ready=Clock::now();
    if (ready>deadline) return late();
    auto* h=static_cast<rhi::RHIMeshlet*>(device.MapBuffer(headers));
    auto* v=static_cast<u32*>(device.MapBuffer(indices));
    auto* t=static_cast<u8*>(device.MapBuffer(triangles));
    const bool ok=h && v && t;
    if (ok) {
        if (compact) {
            // Compact retained intervals toward the pinned prefix, in their
            // original order. No second buffer or disk reread is necessary.
            auto pack=[&](auto* dest, u32 DagRegion::*field) {
                auto order=cut.owners;
                std::sort(order.begin(),order.end(),[&](u32 a,u32 b) {
                    if (dirty[a]!=dirty[b]) return dirty[a]<dirty[b];
                    return next.meshes[a].offset.*field < next.meshes[b].offset.*field;
                });
                u32 cursor=next.pinned.*field;
                for (auto i : order) {
                    auto& m=next.meshes[i];
                    if (!dirty[i] && cursor!=m.offset.*field)
                        std::memmove(dest+cursor,dest+(m.offset.*field),sizeof(*dest)*(m.count.*field));
                    m.offset.*field=cursor;
                    cursor+=m.count.*field;
                }
            };
            pack(v,&DagRegion::index);
            pack(t,&DagRegion::triangle);
        }
        for (const auto& patch : cut.patches) {
            const auto& m=next.meshes[patch.mesh];
            std::memcpy(v+m.offset.index,cut.indices.get()+patch.staging.index,4ull*m.count.index);
            std::memcpy(t+m.offset.triangle,cut.triangles.get()+patch.staging.triangle,m.count.triangle);
        }
        std::fill(eligible.begin(),eligible.end(),0);
        for (auto i : cut.owners) {
            auto& p=pool.pages[i];
            const auto& offset=next.meshes[i].offset;
            if (offset.index!=p.previousIndex || offset.triangle!=p.previousByte) {
                for (u32 j=p.first;j<p.first+p.count;++j) {
                    h[j].vertex_offset=h[j].vertex_offset-p.previousIndex+offset.index;
                    h[j].triangle_offset=h[j].triangle_offset-p.previousByte+offset.triangle;
                }
                p.previousIndex=offset.index;
                p.previousByte=offset.triangle;
            }
            eligible[p.owner]=1;
        }
        pool.layout=std::move(next);
        pool.active=std::move(cut.owners);
        pool.anchor=camera;
        pool.valid=true;
        ++generation;
    }
    if (h) device.UnmapBuffer(headers);
    if (v) device.UnmapBuffer(indices);
    if (t) device.UnmapBuffer(triangles);
    if (std::getenv("PRIMAL_DAG_STREAM_STATS"))
        PRIMAL_LOG_STREAM(Info,"Render") << "[DagCut] frame=" << frame << " generation=" << generation
            << " ready=" << ok << " owners=" << pool.active.size() << " budget=" << pool.bytes
            << " payload=" << (pool.layout.live.Bytes()-pool.layout.pinned.Bytes())
            << " read_bytes=" << 4ull*cut.indexCount+cut.byteCount << " repack=" << compact
            << " wait_ms=" << std::chrono::duration<double,std::milli>(ready-start).count();
    return ok;
}

void StaticDagScene::Release(rhi::RHIDeviceBase& device) {
    if (hierarchy!=rhi::handles::INVALID_RESOURCE) device.DestroyBuffer(hierarchy);
    *this={};
}
} // namespace prism::graphics::nanite

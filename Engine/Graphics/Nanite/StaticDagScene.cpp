#include "StaticDagScene.h"
#include "StaticDagFile.h"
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
        const u32 firstVertex = u32(vertices.size());
        const u32 firstTriangle = u32(triangles.size());
        for (auto v : file.vertices) vertices.push_back(posBase+v);
        for (auto t : file.triangles) triangles.push_back(t);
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
        if (!file.Load(directory,*asset)) continue;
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
        data.AddGeometry(file,*asset,i,start,count,headers,vertices,triangles,map);
        eligible[i]=1;
        ++loaded;
    }
    if (data.tasks.empty()) { eligible.clear(); return; }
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

void StaticDagScene::Release(rhi::RHIDeviceBase& device) {
    if (hierarchy!=rhi::handles::INVALID_RESOURCE) device.DestroyBuffer(hierarchy);
    *this={};
}
} // namespace prism::graphics::nanite

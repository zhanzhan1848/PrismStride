#include "GeometryFirstHit.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace prism::graphics::ray_geometry {
static bool finite(float f) { volatile u32 bits=std::bit_cast<u32>(f); return (bits&0x7f800000u)!=0x7f800000u; }
std::shared_ptr<const MeshBLAS> BuildMeshBLAS(const rhi::RHIMeshAsset& m) {
    if (!m.num_vertices || !m.num_indices || m.num_indices%3 ||
        (m.index_size!=2 && m.index_size!=4) ||
        m.position_buffer.size()!=u64(m.num_vertices)*12 ||
        m.index_buffer.size()!=u64(m.num_indices)*m.index_size) return {};
    prism::utl::vector<math::v3> positions; positions.resize(m.num_vertices);
    for(u32 i=0;i<m.num_vertices;++i) { float xyz[3]; std::memcpy(xyz,m.position_buffer.data()+u64(i)*12,12); positions[i]={xyz[0],xyz[1],xyz[2]}; }
    for (const auto& p:positions) if (!finite(p.x)||!finite(p.y)||!finite(p.z)) return {};
    prism::utl::vector<u32> indices; indices.resize(m.num_indices);
    for (u32 i=0;i<m.num_indices;++i) {
        u32 v=0; std::memcpy(&v,m.index_buffer.data()+u64(i)*m.index_size,m.index_size);
        if (v>=m.num_vertices) return {}; indices[i]=v;
    }
    utl::BVH bvh; bvh.Build(positions,indices);
    // Fixed GPU stacks are part of the contract, never silently truncate.
    if (bvh.GetStats().max_depth>=63) return {};
    auto result=std::make_shared<MeshBLAS>(); result->geometry_digest=rhi::ComputeGeometryDigest(m); bvh.Export(result->nodes,result->triangles);
    for (const auto& t:result->triangles) for (u32 k=0;k<3;++k)
        if (!finite(t.e1[k])||!finite(t.e2[k])) return {};
    return result;
}
std::shared_ptr<const MeshBLAS> RefitMeshPose(const MeshBLAS& bind, const rhi::RHIMeshAsset& asset,
                                            std::span<const f32> positions) {
    if (positions.size() != 3ull * asset.num_vertices || bind.triangles.size() * 3 != asset.num_indices ||
        (asset.index_size != 2 && asset.index_size != 4) ||
        asset.index_buffer.size() != u64(asset.num_indices) * asset.index_size) return {};
    auto mesh = std::make_shared<MeshBLAS>(bind);
    mesh->geometry_digest = rhi::card_surface_identity::Hash(positions.data(), positions.size_bytes(),
                                                            bind.geometry_digest);
    // The builder emits parents before both children. A reverse walk can
    // therefore recompute every bound without repartitioning the triangles.
    for (size_t n = mesh->nodes.size(); n-- > 0;) {
        auto& node = mesh->nodes[n];
        const auto& link = node.links;
        if (!link[3]) {
            const auto& a = mesh->nodes[link[0]];
            const auto& b = mesh->nodes[link[1]];
            for (u32 axis = 0; axis < 3; ++axis) {
                node.lo[axis] = std::min(a.lo[axis], b.lo[axis]);
                node.hi[axis] = std::max(a.hi[axis], b.hi[axis]);
            }
            continue;
        }
        for (u32 t = 0; t < link[3]; ++t) {
            auto& tri = mesh->triangles[link[2] + t];
            const auto primitive = std::bit_cast<u32>(tri.a[3]);
            if (primitive >= bind.triangles.size()) return {};
            const f32* vertex[3];
            for (u32 v = 0; v < 3; ++v) {
                u32 index = 0;
                const auto offset = (size_t(primitive) * 3 + v) * asset.index_size;
                std::memcpy(&index, asset.index_buffer.data() + offset, asset.index_size);
                if (index >= asset.num_vertices) return {};
                vertex[v] = positions.data() + 3ull * index;
            }
            for (u32 k = 0; k < 3; ++k) {
                const f32 a = vertex[0][k], b = vertex[1][k], c = vertex[2][k];
                tri.a[k] = a;
                tri.e1[k] = b - a;
                tri.e2[k] = c - a;
                if (!finite(a) || !finite(tri.e1[k]) || !finite(tri.e2[k])) return {};
                node.lo[k] = std::min({t ? node.lo[k] : a, a, b, c});
                node.hi[k] = std::max({t ? node.hi[k] : a, a, b, c});
            }
        }
    }
    return mesh;
}

bool SceneBVH::Build(std::span<const InstanceInput> inputs) {
    return BuildInternal(inputs, nullptr, false);
}
bool SceneBVH::BuildMoving(std::span<const InstanceInput> inputs, bool& reusedMeshes, bool allowRefit) {
    return BuildInternal(inputs, &reusedMeshes, allowRefit);
}
void SceneBVH::RefitBounds(u32 node, const Node& bounds) {
    for (u32 k = 0; k < 3; ++k) {
        top[node].lo[k] = bounds.lo[k];
        top[node].hi[k] = bounds.hi[k];
    }
    while (node != 0) {
        node = parents_[node];
        auto& parent = top[node];
        const auto& a = top[parent.links[0]];
        const auto& b = top[parent.links[1]];
        bool changed = false;
        for (u32 k = 0; k < 3; ++k) {
            const float low = std::min(a.lo[k], b.lo[k]);
            const float high = std::max(a.hi[k], b.hi[k]);
            changed |= low != parent.lo[k] || high != parent.hi[k];
            parent.lo[k] = low;
            parent.hi[k] = high;
        }
        if (!changed) break;
    }
}
bool SceneBVH::BuildInternal(std::span<const InstanceInput> inputs, bool* reusedMeshes, bool allowRefit) {
    refitted_leaves_ = 0;
    if (reusedMeshes) *reusedMeshes = false;
    if (inputs.empty()) { *this = {}; return false; }
    // A digest alone does not identify a packed layout (e.g. SAH variants).
    // Match the live immutable assets in input order, before TLAS sorting.
    const bool reuse = reusedMeshes && std::equal(inputs.begin(), inputs.end(),
        sources_.begin(), sources_.end(), [](const InstanceInput& in, const PackedSource& source) {
            return in.instance_id == source.instance && in.mesh &&
                bool(in.bind_mesh) == (source.pose_range != ~0u) &&
                (in.bind_mesh ? in.bind_mesh : in.mesh) == source.mesh.lock();
        });
    const bool refit = allowRefit && reuse && !leaves_.empty();
    unchanged_prefix_ = refit ? static_cast<u32>(inputs.size()) : 0;
    if (!reuse) {
        *this = {};
        if (reusedMeshes) sources_.reserve(inputs.size());
    } else if (!refit) {
        top.clear();
        instances.clear();
        leaves_.clear();
        parents_.clear();
    }
    struct Entry { Node bounds; Instance instance; u32 source; };
    std::vector<Entry> entries;
    if (!refit) entries.reserve(inputs.size());
    std::unordered_map<const MeshBLAS*,u32> roots;
    if (!reuse) {
        // Assign offsets in input order. Repeated instances share one packed BLAS.
        u64 nodes = 0, tris = 0;
        for (const auto& in : inputs) {
            if (!in.mesh || in.mesh->nodes.empty() || in.mesh->triangles.empty()) return false;
            if (!roots.emplace(in.mesh.get(), u32(nodes)).second) {
                if (in.bind_mesh) return false; // Each pose needs a private range.
                continue;
            }
            nodes += in.mesh->nodes.size();
            tris += in.mesh->triangles.size();
            if (nodes > std::numeric_limits<u32>::max() || tris > std::numeric_limits<u32>::max()) return false;
        }
        bottom.reserve(nodes);
        triangles.reserve(tris);
    }
    for (u32 i = 0; i < inputs.size(); ++i) {
        const auto& in = inputs[i];
        bool posed = false;
        if (reuse && in.bind_mesh) {
            auto& range = pose_ranges_[sources_[i].pose_range];
            if (in.mesh->nodes.size() != range.nodes || in.mesh->triangles.size() != range.triangles) {
                *this = {};
                return false;
            }
            if (range.digest != in.mesh->geometry_digest) {
                // The bind topology is immutable. Only bounds and positions
                // change. Keep the rebased child links and primitive IDs.
                for (u32 j = 0; j < range.nodes; ++j) {
                    auto& dst = bottom[range.root + j];
                    const auto& src = in.mesh->nodes[j];
                    std::memcpy(dst.lo, src.lo, sizeof(dst.lo));
                    std::memcpy(dst.hi, src.hi, sizeof(dst.hi));
                }
                std::copy(in.mesh->triangles.begin(), in.mesh->triangles.end(), triangles.begin() + range.first);
                range.digest = in.mesh->geometry_digest;
                posed = true;
            }
        }
        if (refit && !posed && std::memcmp(&leaves_[i].world, &in.world, sizeof(in.world)) == 0) continue;
        double w[3][4];
        for(u32 r=0;r<3;++r) for(u32 c=0;c<4;++c) {
            const float v=math::elem(in.world,c,r);
            if(!finite(v)) { *this={}; return false; } w[r][c]=v;
        }
        for(u32 c=0;c<4;++c) {
            const float v=math::elem(in.world,c,3);
            if(!finite(v) || v!=(c==3?1.f:0.f)) { *this={}; return false; }
        }
        const double det=w[0][0]*(w[1][1]*w[2][2]-w[1][2]*w[2][1])-
            w[0][1]*(w[1][0]*w[2][2]-w[1][2]*w[2][0])+w[0][2]*(w[1][0]*w[2][1]-w[1][1]*w[2][0]);
        if(std::abs(det)<1e-20) { *this={}; return false; }
        Entry e{};
        for(u32 r=0;r<3;++r) {
            const u32 a=(r+1)%3,b=(r+2)%3;
            for(u32 c=0;c<3;++c) {
                const u32 d=(c+1)%3,f=(c+2)%3;
                e.instance.inverse_rows[r][c]=float((w[d][a]*w[f][b]-w[d][b]*w[f][a])/det);
            }
            double translation=0;
            for(u32 c=0;c<3;++c) translation-=e.instance.inverse_rows[r][c]*w[c][3];
            e.instance.inverse_rows[r][3]=float(translation);
            for(float v:e.instance.inverse_rows[r]) if(!finite(v)) { *this={}; return false; }
            double lo=w[r][3],hi=lo;
            const auto& bound=in.mesh->nodes[0];
            for(u32 c=0;c<3;++c) {
                double x=w[r][c]*bound.lo[c],y=w[r][c]*bound.hi[c];
                lo+=std::min(x,y); hi+=std::max(x,y);
            }
            e.bounds.lo[r]=std::nextafter(float(lo),-std::numeric_limits<float>::infinity());
            e.bounds.hi[r]=std::nextafter(float(hi),std::numeric_limits<float>::infinity());
            if(!finite(e.bounds.lo[r])||!finite(e.bounds.hi[r])) { *this={}; return false; }
        }
        if (refit) {
            unchanged_prefix_ = std::min(unchanged_prefix_, i);
            auto& leaf = leaves_[i];
            leaf.world = in.world;
            auto& instance = instances[top[leaf.node].links[2]];
            std::memcpy(instance.inverse_rows, e.instance.inverse_rows, sizeof(instance.inverse_rows));
            instance.pad[0] = u32(in.mesh->geometry_digest);
            instance.pad[1] = u32(in.mesh->geometry_digest >> 32u);
            RefitBounds(leaf.node, e.bounds);
            ++refitted_leaves_;
            continue;
        }
        e.source = i;
        if (reuse) {
            e.instance.root = sources_[i].root;
        } else {
            const u32 base = roots.at(in.mesh.get());
            if (base == bottom.size()) {
                const u32 triBase=u32(triangles.size());
                for(auto node:in.mesh->nodes) {
                    if(node.links[3]) node.links[2]+=triBase;
                    else { node.links[0]+=base; node.links[1]+=base; }
                    bottom.push_back(node);
                }
                for(auto t:in.mesh->triangles) triangles.push_back(t);
            }
            e.instance.root = base;
            if (reusedMeshes) {
                sources_.push_back({in.bind_mesh ? in.bind_mesh : in.mesh, in.instance_id, base});
                if (in.bind_mesh) {
                    const auto count = u32(in.mesh->triangles.size());
                    sources_.back().pose_range = u32(pose_ranges_.size());
                    pose_ranges_.push_back({base, u32(in.mesh->nodes.size()), u32(triangles.size()) - count,
                                            count, in.mesh->geometry_digest});
                }
            }
        }
        e.instance.instance_id=in.instance_id;
        e.instance.pad[0]=u32(in.mesh->geometry_digest); e.instance.pad[1]=u32(in.mesh->geometry_digest>>32u); entries.push_back(e);
    }
    if (reusedMeshes) *reusedMeshes = reuse;
    if (refit) return true;
    if (allowRefit) {
        leaves_.resize(inputs.size());
        parents_.resize(2 * inputs.size() - 1);
    }
    auto build=[&](auto&& self,u32 begin,u32 end)->u32 {
        u32 at=u32(top.size()); Node n{};
        for(u32 k=0;k<3;++k) {
            n.lo[k]=std::numeric_limits<float>::max(); n.hi[k]=-n.lo[k];
            for(u32 i=begin;i<end;++i) { n.lo[k]=std::min(n.lo[k],entries[i].bounds.lo[k]); n.hi[k]=std::max(n.hi[k],entries[i].bounds.hi[k]); }
        }
        top.push_back(n);
        if(end-begin==1) {
            const auto& entry = entries[begin];
            top[at].links[2] = u32(instances.size());
            top[at].links[3] = 1;
            instances.push_back(entry.instance);
            if (allowRefit) leaves_[entry.source] = {inputs[entry.source].world, at};
        }
        else {
            u32 axis=0; for(u32 k=1;k<3;++k) if(n.hi[k]-n.lo[k]>n.hi[axis]-n.lo[axis]) axis=k;
            u32 mid=begin+(end-begin)/2;
            std::nth_element(entries.begin()+begin,entries.begin()+mid,entries.begin()+end,[&](const Entry& a,const Entry& b){
                return double(a.bounds.lo[axis])+a.bounds.hi[axis]<double(b.bounds.lo[axis])+b.bounds.hi[axis]; });
            u32 left=self(self,begin,mid),right=self(self,mid,end);
            top[at].links[0]=left; top[at].links[1]=right;
            if (allowRefit) parents_[left] = parents_[right] = at;
        } return at;
    }; build(build,0,u32(entries.size()));
    return true;
}
// R4: 参数名对齐头文件 tmin/tmax——Windows 侧 rpcndr.h 把 near/far 定义为
// 空宏（`near<0` → `<0` 等语法错级联）。
static bool box(const Node& n,const float* o,const float* d,float tmin,float tmax) {
    for(u32 k=0;k<3;++k) {
        if(d[k]==0.f) { if(o[k]<n.lo[k]||o[k]>n.hi[k]) return false; }
        else { float a=(n.lo[k]-o[k])/d[k],b=(n.hi[k]-o[k])/d[k]; tmin=std::max(tmin,std::min(a,b)); tmax=std::min(tmax,std::max(a,b)); if(tmin>tmax) return false; }
    } return true;
}
int Trace(const SceneBVH& scene,const float* o,const float* d,float tmin,float tmax,Hit& hit,
          const HitCoverage& coverage) {
    hit={}; hit.t=tmax;
    if(!finite(tmin)||!finite(tmax)||tmin<0||tmin>=tmax||scene.top.empty()) return -1;
    double norm=0; for(u32 k=0;k<3;++k) { if(!finite(o[k])||!finite(d[k])) return -1; norm+=double(d[k])*d[k]; }
    if(norm==0) return -1;
    u32 stack[64]{0},sp=1; bool found=false;
    float visitLimit = tmax;
    while(sp) {
        const auto& n=scene.top[stack[--sp]]; if(!box(n,o,d,tmin,visitLimit)) continue;
        if(!n.links[3]) { if(sp+2>64) return -1; stack[sp++]=n.links[0]; stack[sp++]=n.links[1]; continue; }
        const auto& inst=scene.instances[n.links[2]]; float localO[3],localD[3];
        for(u32 r=0;r<3;++r) {
            localO[r]=inst.inverse_rows[r][3]; localD[r]=0;
            for(u32 c=0;c<3;++c) { localO[r]+=inst.inverse_rows[r][c]*o[c]; localD[r]+=inst.inverse_rows[r][c]*d[c]; }
            if (!finite(localO[r]) || !finite(localD[r])) return -1;
        }
        // Do not normalize localD: the ray parameter must remain world-space t.
        u32 bs[64]{inst.root},bp=1;
        while(bp) {
            const auto& b=scene.bottom[bs[--bp]]; if(!box(b,localO,localD,tmin,visitLimit)) continue;
            if(!b.links[3]) { if(bp+2>64) return -1; bs[bp++]=b.links[0]; bs[bp++]=b.links[1]; continue; }
            for(u32 i=0;i<b.links[3];++i) {
                const auto& tri=scene.triangles[b.links[2]+i];
                // Evaluate both barycentric numerators with the same cross
                // product. When two triangles share A and an edge, swapping
                // that edge between e1 and e2 must only flip the sign.
                double v[3], normal[3], cross[3];
                for (u32 k = 0; k < 3; ++k) v[k] = double(localO[k]) - tri.a[k];
                for (u32 k = 0; k < 3; ++k) {
                    const u32 a = (k + 1) % 3, c = (k + 2) % 3;
                    normal[k] = double(tri.e1[a]) * tri.e2[c] - double(tri.e1[c]) * tri.e2[a];
                    cross[k] = v[a] * localD[c] - v[c] * localD[a];
                }
                const auto dot = [](const auto& a, const auto& b) {
                    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                };
                const double det = -dot(normal, localD);
                if (det == 0) continue;
                const double u = dot(cross, tri.e2) / det;
                if (u < 0 || u > 1) continue;
                const double bary = -dot(cross, tri.e1) / det;
                const double t = dot(normal, v) / det;
                // Preserve the original segment endpoints at full precision.
                // Compare candidates in the reported precision so a rounded
                // down hit cannot hide an equal-distance, lower-ID candidate.
                if(bary<0||u+bary>1||t<tmin||t>tmax||float(t)>hit.t) continue;
                u32 id=std::bit_cast<u32>(tri.a[3]);
                if(found && float(t)==hit.t && (inst.instance_id>hit.instance_id || (inst.instance_id==hit.instance_id && id>=hit.triangle_id))) continue;
                // The inverse has the same handedness as the world transform.
                // det above is already the negative local normal/direction dot.
                const auto& m = inst.inverse_rows;
                double handedness = 0;
                for (u32 k = 0; k < 3; ++k) {
                    const u32 a = (k + 1) % 3, b = (k + 2) % 3;
                    handedness += m[0][k] * (double(m[1][a])*m[2][b] - double(m[1][b])*m[2][a]);
                }
                const Hit candidate{float(t),float(u),float(bary),inst.instance_id,id,det * handedness > 0,
                                    u64(inst.pad[0])|(u64(inst.pad[1])<<32u)};
                if (coverage) {
                    const int covered = coverage(candidate);
                    if (covered < 0) return -1;
                    if (!covered) continue;
                }
                hit = candidate;
                found = true;
                // The float slab entry can round one step above the triangle.
                visitLimit = std::nextafter(hit.t, tmax);
            }
        }
    } return found?1:0;
}
}

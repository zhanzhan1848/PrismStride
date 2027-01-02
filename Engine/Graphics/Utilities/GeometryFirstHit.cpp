#include "GeometryFirstHit.h"
#include "CPUStallAudit.h"
#include "Animation/PoseDigests.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace prism::graphics::ray_geometry {
static bool finite(float f) { volatile u32 bits=std::bit_cast<u32>(f); return (bits&0x7f800000u)!=0x7f800000u; }
std::shared_ptr<const MeshBLAS> BuildMeshBLAS(const rhi::RHIMeshAsset& m) {
    // LoadOrBuildMeshBLAS can satisfy a cache hit from the stored digest
    // alone. Only a miss needs a temporary copy of this mesh's wire data.
    if (m.vertex_pages) {
        auto copy = m;
        if (!rhi::MaterializeVertexBuffers(copy)) return {};
        auto built = BuildMeshBLAS(copy);
        if (!built || built->geometry_digest != rhi::ComputeGeometryDigest(m)) return {};
        return built;
    }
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
static std::shared_ptr<const MeshBLAS> RefitPose(const MeshBLAS& bind, const rhi::RHIMeshAsset& asset,
                                                 std::span<const f32> positions, PoseParallelFor run,
                                                 std::shared_ptr<MeshBLAS>& mesh, u64 knownDigest = 0) {
    if (positions.size() != 3ull * asset.num_vertices || bind.triangles.size() * 3 != asset.num_indices ||
        (asset.index_size != 2 && asset.index_size != 4) ||
        asset.index_buffer.size() != u64(asset.num_indices) * asset.index_size) return {};
    // Links, primitive IDs and padding stay immutable. Each refit overwrites
    // every triangle, all leaf and parent bounds, and the position digest.
    if (!mesh) mesh = std::make_shared<MeshBLAS>(bind);
    const auto refitLeaf = [&](size_t n) -> bool {
        auto& node = mesh->nodes[n];
        const auto& link = node.links;
        if (!link[3]) return true;
        for (u32 t = 0; t < link[3]; ++t) {
            auto& tri = mesh->triangles[link[2] + t];
            const auto primitive = std::bit_cast<u32>(tri.a[3]);
            if (primitive >= bind.triangles.size()) return {};
            // The index stream is byte packed. Decode a complete triangle
            // with fixed-size, unaligned-safe loads for either supported width.
            const auto* indices = asset.index_buffer.data() + size_t(primitive) * 3 * asset.index_size;
            u32 index[3];
            if (asset.index_size == 4) {
                std::memcpy(index, indices, sizeof(index));
            } else {
                u16 narrow[3];
                std::memcpy(narrow, indices, sizeof(narrow));
                for (u32 v = 0; v < 3; ++v) index[v] = narrow[v];
            }
            const f32* vertex[3];
            for (u32 v = 0; v < 3; ++v) {
                if (index[v] >= asset.num_vertices) return {};
                vertex[v] = positions.data() + 3ull * index[v];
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
        return true;
    };
    const auto refitParent = [&](size_t n) {
        auto& node = mesh->nodes[n];
        const auto& a = mesh->nodes[node.links[0]];
        const auto& b = mesh->nodes[node.links[1]];
        for (u32 axis = 0; axis < 3; ++axis) {
            node.lo[axis] = std::min(a.lo[axis], b.lo[axis]);
            node.hi[axis] = std::max(a.hi[axis], b.hi[axis]);
        }
    };
    // Leaves own disjoint triangle spans. Hash the original byte stream in
    // one task so the identity does not depend on worker count or ordering.
    static const bool small = cpu_stall_audit::Flag("PRIMAL_POSE_SMALL_RANGES");
    const u32 block = run && small ? 1024u : 4096u;
    static const bool localBounds = [] {
        const char* value = std::getenv("PRIMAL_POSE_LOCAL_BOUNDS");
        return !value || std::strcmp(value, "0") != 0;
    }();
    const bool local = run && localBounds;
    // Both block sizes own whole words. A set bit denotes a parent with
    // at least one descendant outside its block, transitively.
    std::vector<u64> pending(local ? (mesh->nodes.size() + 63) / 64 : 0);
    std::atomic<bool> valid{true};
    const auto update = [&](u32 i) {
        if (i == 0) {
            mesh->geometry_digest = knownDigest ? knownDigest :
                rhi::card_surface_identity::Hash(positions.data(), positions.size_bytes(), bind.geometry_digest);
            return;
        }
        const size_t first = size_t(i - 1) * block;
        const size_t end = std::min<size_t>(first + block, mesh->nodes.size());
        if (!local) {
            for (size_t n = first; n < end; ++n) {
                if (!refitLeaf(n)) { valid.store(false, std::memory_order_relaxed); return; }
            }
            return;
        }
        // Parents precede children. Walk backwards and never read a child
        // or its pending bit across blocks. Reset our words on serial retry.
        std::fill(pending.begin() + first / 64, pending.begin() + (end + 63) / 64, u64{0});
        const auto ready = [&](u32 child) {
            return child >= first && child < end && !(pending[child / 64] & (u64{1} << (child % 64)));
        };
        for (size_t n = end; n-- > first;) {
            const auto& link = mesh->nodes[n].links;
            if (link[3]) {
                if (!refitLeaf(n)) { valid.store(false, std::memory_order_relaxed); return; }
            } else if (ready(link[0]) && ready(link[1])) {
                refitParent(n);
            } else {
                pending[n / 64] |= u64{1} << (n % 64);
            }
        }
    };
    const u32 count = 1 + static_cast<u32>((mesh->nodes.size() + block - 1) / block);
    {
        cpu_stall_audit::Scope phase("pose.leaves");
        if (run) run(count, update);
        else for (u32 i = 0; i < count; ++i) update(i);
    }
    if (!valid.load(std::memory_order_relaxed)) return {};
    // The builder emits each parent before both children.
    cpu_stall_audit::Scope phase("pose.parents");
    if (local) {
        for (size_t w = pending.size(); w-- > 0;) {
            for (u64 bits = pending[w]; bits;) {
                const auto bit = 63 - std::countl_zero(bits);
                refitParent(w * 64 + bit);
                bits ^= u64{1} << bit;
            }
        }
    } else {
        for (size_t n = mesh->nodes.size(); n-- > 0;)
            if (!mesh->nodes[n].links[3]) refitParent(n);
    }
    return mesh;
}

std::shared_ptr<const MeshBLAS> RefitMeshPose(const MeshBLAS& bind, const rhi::RHIMeshAsset& asset,
                                             std::span<const f32> positions, PoseParallelFor run) {
    std::shared_ptr<MeshBLAS> mesh;
    return RefitPose(bind, asset, positions, run, mesh);
}

std::shared_ptr<const MeshBLAS> MeshPoseRefitter::Refit(const rhi::RHIMeshAsset& asset,
                                                       std::span<const f32> positions, PoseParallelFor run,
                                                       std::span<const f32> skinMatrices, bool verify) {
    // Only memoize the serial position digest. Keep refreshing every triangle
    // and bound, even on a looping animation. No additional BLAS is retained.
    source_ = DigestSource::Computed;
    u64 knownDigest = baked_ ? baked_->find(bind_->geometry_digest, skinMatrices) : 0;
    if (knownDigest) source_ = DigestSource::Offline;
    if (!knownDigest && !skinMatrices.empty()) {
        for (const auto& entry : recent_) {
            if (entry.matrices.size() == skinMatrices.size() &&
                std::memcmp(entry.matrices.data(), skinMatrices.data(), skinMatrices.size_bytes()) == 0) {
                knownDigest = entry.digest;
                source_ = DigestSource::Recent;
                break;
            }
        }
    }
    for (auto& slot : slots_) {
        if (slot.use_count() > 1) continue;
        // Cross-check the first baked hit against this platform's live
        // positions. In verification runs check every hit, including FIFO.
        if (knownDigest && (verify || (source_ == DigestSource::Offline && !checked_bake_))) {
            const u64 actual = rhi::card_surface_identity::Hash(
                positions.data(), positions.size_bytes(), bind_->geometry_digest);
            if (actual != knownDigest) {
                baked_.reset();
                recent_.clear();
                next_ = 0;
                source_ = DigestSource::Mismatch;
                knownDigest = actual;
            } else if (source_ == DigestSource::Offline) {
                checked_bake_ = true;
            }
        }
        auto result = RefitPose(*bind_, asset, positions, run, slot, knownDigest);
        if (result && !knownDigest && !skinMatrices.empty()) {
            // Offline rows never compete with new blends or unevaluated clips.
            constexpr size_t history = 128;
            if (recent_.size() < history) recent_.emplace_back();
            auto& entry = recent_[next_];
            entry.matrices.assign(skinMatrices.begin(), skinMatrices.end());
            entry.digest = result->geometry_digest;
            next_ = (next_ + 1) % history;
        }
        return result;
    }
    // A reader retained both previous poses. Leave them intact.
    source_ = DigestSource::Computed;
    return RefitMeshPose(*bind_, asset, positions, run);
}

bool SceneBVH::Build(std::span<const InstanceInput> inputs) {
    return BuildInternal(inputs, nullptr, false, nullptr);
}
bool SceneBVH::BuildMoving(std::span<const InstanceInput> inputs, bool& reusedMeshes, bool allowRefit,
                           PoseParallelFor packPose) {
    return BuildInternal(inputs, &reusedMeshes, allowRefit, packPose);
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
bool SceneBVH::BuildInternal(std::span<const InstanceInput> inputs, bool* reusedMeshes, bool allowRefit,
                             PoseParallelFor packPose) {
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
    struct Entry { Node bounds; Instance instance; u32 source; };
    std::vector<Entry> entries;
    if (!refit) entries.reserve(inputs.size());
    std::unordered_map<const MeshBLAS*,u32> roots;
    size_t keptSources = 0;
    if (!reuse) {
        // A spawned or expired mesh changes the TLAS, but need not displace
        // the earlier immutable BLAS. Keep only a verified, contiguous prefix.
        roots.reserve(inputs.size());
        u64 nodes = 0, tris = 0;
        bool retaining = allowRefit && reusedMeshes;
        PackedPrefix packed{};
        size_t keptPoses = 0;
        retained_meshes_ = {};
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& in = inputs[i];
            if (!in.mesh || in.mesh->nodes.empty() || in.mesh->triangles.empty()) { *this = {}; return false; }
            const auto [root, first] = roots.emplace(in.mesh.get(), u32(nodes));
            if (first) {
                nodes += in.mesh->nodes.size();
                tris += in.mesh->triangles.size();
                if (nodes > std::numeric_limits<u32>::max() || tris > std::numeric_limits<u32>::max()) {
                    *this = {};
                    return false;
                }
            } else if (in.bind_mesh) {
                *this = {};
                return false; // Each pose needs a private range.
            }
            retaining = retaining && i < sources_.size() && sources_[i].root == root->second &&
                sources_[i].instance == in.instance_id && (sources_[i].pose_range != ~0u) == bool(in.bind_mesh) &&
                sources_[i].mesh.lock() == (in.bind_mesh ? in.bind_mesh : in.mesh);
            if (!retaining) continue;
            // Pose links are already rebased. Update its bounds/triangles in
            // place below, but only the immutable prefix can skip GPU upload.
            if (in.bind_mesh) ++keptPoses;
            packed = {u32(nodes), u32(tris)};
            if (!keptPoses) retained_meshes_ = packed;
            ++keptSources;
        }
        sources_.resize(keptSources);
        pose_ranges_.resize(keptPoses);
        if (reusedMeshes) sources_.reserve(inputs.size());
        bottom.resize(packed.nodes);
        triangles.resize(packed.triangles);
        // Leave one small allocation block for transient geometry in moving scenes.
        if (bottom.capacity() < nodes) bottom.reserve(nodes + (allowRefit ? 65536 / sizeof(Node) : 0));
        if (triangles.capacity() < tris) triangles.reserve(tris + (allowRefit ? 65536 / sizeof(Triangle) : 0));
    }
    for (u32 i = 0; i < inputs.size(); ++i) {
        const auto& in = inputs[i];
        bool posed = false;
        const bool keepLayout = reuse || i < keptSources;
        if (keepLayout && in.bind_mesh) {
            auto& range = pose_ranges_[sources_[i].pose_range];
            if (in.mesh->nodes.size() != range.nodes || in.mesh->triangles.size() != range.triangles) {
                *this = {};
                return false;
            }
            if (range.digest != in.mesh->geometry_digest) {
                // The bind topology is immutable. Only bounds and positions
                // change. Keep the rebased child links and primitive IDs.
                const u32 records = std::max(range.nodes, range.triangles);
                const u32 blocks = packPose ? std::min(8u, 1u + (records - 1u) / 16384u) : 1u;
                // Partition each array independently. The synchronous runner
                // finishes all writers before publishing the new digest.
                const auto copyBlock = [&](u32 block) {
                    const auto split = [blocks](u32 count, u32 at) { return u32(u64(count) * at / blocks); };
                    const auto end = split(range.nodes, block + 1);
                    for (u32 j = split(range.nodes, block); j < end; ++j) {
                        auto& dst = bottom[range.root + j];
                        const auto& src = in.mesh->nodes[j];
                        std::memcpy(dst.lo, src.lo, sizeof(dst.lo));
                        std::memcpy(dst.hi, src.hi, sizeof(dst.hi));
                    }
                    const auto first = split(range.triangles, block);
                    const auto last = split(range.triangles, block + 1);
                    std::copy(in.mesh->triangles.data() + first, in.mesh->triangles.data() + last,
                              triangles.data() + range.first + first);
                };
                if (blocks > 1) packPose(blocks, copyBlock);
                else copyBlock(0);
                range.digest = in.mesh->geometry_digest;
                posed = true;
            }
        }
        // When only the suffix changes, the old TLAS still holds the current
        // world bounds and inverse of every unchanged owner. Reuse those
        // records without paging in the root of every immutable mesh again.
        if (allowRefit && keepLayout && !posed && i < leaves_.size() &&
            std::memcmp(&leaves_[i].world, &in.world, sizeof(in.world)) == 0) {
            if (refit) continue;
            const auto& leaf = top[leaves_[i].node];
            entries.push_back({leaf, instances[leaf.links[2]], i});
            continue;
        }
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
            // The release build assumes finite operands. An infinite target for
            // nextafter can become an undefined argument under -ffast-math.
            constexpr float limit = std::numeric_limits<float>::max();
            const float lower = float(lo), upper = float(hi);
            if (!finite(lower) || !finite(upper) || lower == -limit || upper == limit) {
                *this = {};
                return false;
            }
            e.bounds.lo[r] = std::nextafter(lower, -limit);
            e.bounds.hi[r] = std::nextafter(upper, limit);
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
        if (keepLayout) {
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
    top.clear();
    instances.clear();
    leaves_.clear();
    parents_.clear();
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

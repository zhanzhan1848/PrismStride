#include "ClusterDag.h"

#include "meshoptimizer.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <queue>
#include <vector>

namespace prism::tools::cluster_dag {
namespace {

struct Aabb {
    f32 lo[3]{FLT_MAX, FLT_MAX, FLT_MAX};
    f32 hi[3]{-FLT_MAX, -FLT_MAX, -FLT_MAX};

    void expand(f32 x, f32 y, f32 z) noexcept {
        if (x < lo[0]) lo[0] = x;
        if (y < lo[1]) lo[1] = y;
        if (z < lo[2]) lo[2] = z;
        if (x > hi[0]) hi[0] = x;
        if (y > hi[1]) hi[1] = y;
        if (z > hi[2]) hi[2] = z;
    }

    void expand(const Aabb& o) noexcept {
        if (o.lo[0] > o.hi[0]) return;
        expand(o.lo[0], o.lo[1], o.lo[2]);
        expand(o.hi[0], o.hi[1], o.hi[2]);
    }

    f32 surface_area() const noexcept {
        if (lo[0] > hi[0]) return 0.f;
        const f32 sx = hi[0] - lo[0];
        const f32 sy = hi[1] - lo[1];
        const f32 sz = hi[2] - lo[2];
        return 2.f * (sx * sy + sx * sz + sy * sz);
    }

    void to_center_extent(f32 center[3], f32 extent[3]) const noexcept {
        if (lo[0] > hi[0]) {
            center[0] = center[1] = center[2] = 0.f;
            extent[0] = extent[1] = extent[2] = 0.f;
            return;
        }
        for (int k = 0; k < 3; ++k) {
            center[k] = 0.5f * (lo[k] + hi[k]);
            extent[k] = 0.5f * (hi[k] - lo[k]);
        }
    }
};

struct LeafRange {
    u32  first_cluster{0};
    u32  cluster_count{0};
    u32  group_id{0};
    Aabb box{};
    f32  centroid[3]{0.f, 0.f, 0.f};
    f32  lod_center[3]{0.f, 0.f, 0.f};
    f32  lod_radius{0.f};
    f32  max_parent_lod_error{0.f};
};

struct TempChild {
    bool is_leaf{false};
    u32  index{kInvalidRef}; // temp node index if internal, LeafRange index if leaf
};

struct TempNode {
    TempChild children[kHierarchyFanout];
    u32       child_count{0};
};

// 15-bin SAH 2-way split over indices [begin, end). Returns split index in (begin, end).
size_t split_sah_binary(const std::vector<LeafRange>& leaves,
                        std::vector<u32>& order,
                        size_t begin, size_t end) {
    const size_t count = end - begin;
    if (count <= 2) return begin + count / 2;

    Aabb centroid_box{};
    for (size_t i = begin; i < end; ++i) {
        const auto& lf = leaves[order[i]];
        centroid_box.expand(lf.centroid[0], lf.centroid[1], lf.centroid[2]);
    }

    constexpr int kBins = 15;
    int best_axis = -1;
    int best_bin  = -1;
    f32 best_cost = FLT_MAX;

    for (int axis = 0; axis < 3; ++axis) {
        const f32 span = centroid_box.hi[axis] - centroid_box.lo[axis];
        if (span <= 1e-7f) continue;

        Aabb bin_boxes[kBins];
        u32  bin_counts[kBins]{};
        const f32 inv_span = static_cast<f32>(kBins) / span;

        for (size_t i = begin; i < end; ++i) {
            const auto& lf = leaves[order[i]];
            int b = static_cast<int>((lf.centroid[axis] - centroid_box.lo[axis]) * inv_span);
            if (b < 0) b = 0;
            if (b >= kBins) b = kBins - 1;
            bin_boxes[b].expand(lf.box);
            ++bin_counts[b];
        }

        Aabb right_boxes[kBins];
        u32  right_counts[kBins]{};
        Aabb acc_r{};
        u32  cnt_r = 0;
        for (int b = kBins - 1; b >= 0; --b) {
            acc_r.expand(bin_boxes[b]);
            cnt_r += bin_counts[b];
            right_boxes[b] = acc_r;
            right_counts[b] = cnt_r;
        }

        Aabb acc_l{};
        u32  cnt_l = 0;
        for (int b = 0; b < kBins - 1; ++b) {
            acc_l.expand(bin_boxes[b]);
            cnt_l += bin_counts[b];
            const u32 cr = right_counts[b + 1];
            if (cnt_l == 0 || cr == 0) continue;
            const f32 cost = acc_l.surface_area() * static_cast<f32>(cnt_l)
                           + right_boxes[b + 1].surface_area() * static_cast<f32>(cr);
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_bin  = b;
            }
        }
    }

    if (best_axis < 0) {
        // Fallback: median split along longest centroid axis.
        int axis = 0;
        f32 best_span = centroid_box.hi[0] - centroid_box.lo[0];
        for (int k = 1; k < 3; ++k) {
            const f32 s = centroid_box.hi[k] - centroid_box.lo[k];
            if (s > best_span) { best_span = s; axis = k; }
        }
        const size_t mid = begin + count / 2;
        std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end,
                         [&](u32 a, u32 b) { return leaves[a].centroid[axis] < leaves[b].centroid[axis]; });
        return mid;
    }

    const f32 span = centroid_box.hi[best_axis] - centroid_box.lo[best_axis];
    const f32 inv_span = static_cast<f32>(kBins) / span;
    auto it = std::partition(order.begin() + begin, order.begin() + end, [&](u32 idx) {
        int b = static_cast<int>((leaves[idx].centroid[best_axis] - centroid_box.lo[best_axis]) * inv_span);
        if (b < 0) b = 0;
        if (b >= kBins) b = kBins - 1;
        return b <= best_bin;
    });
    const size_t mid = static_cast<size_t>(it - order.begin());
    if (mid == begin || mid == end) return begin + count / 2;
    return mid;
}

// Recursively build a 4-way temporary hierarchy over order[begin..end).
u32 build_temp_4way(const std::vector<LeafRange>& leaves,
                    std::vector<u32>& order,
                    size_t begin, size_t end,
                    std::vector<TempNode>& temp_nodes) {
    const u32 node_idx = static_cast<u32>(temp_nodes.size());
    temp_nodes.emplace_back();

    const size_t count = end - begin;
    if (count <= kHierarchyFanout) {
        TempNode& node = temp_nodes[node_idx];
        node.child_count = static_cast<u32>(count);
        for (size_t i = 0; i < count; ++i) {
            node.children[i] = TempChild{/*is_leaf=*/true, order[begin + i]};
        }
        return node_idx;
    }

    // Two-level SAH binary split → up to 4 spatial buckets.
    const size_t mid = split_sah_binary(leaves, order, begin, end);
    struct Span { size_t b, e; };
    Span buckets[kHierarchyFanout];
    u32 bucket_count = 0;

    auto push_half = [&](size_t b, size_t e) {
        if (e - b >= 2u) {
            const size_t m = split_sah_binary(leaves, order, b, e);
            buckets[bucket_count++] = Span{b, m};
            buckets[bucket_count++] = Span{m, e};
        } else if (e > b) {
            buckets[bucket_count++] = Span{b, e};
        }
    };
    push_half(begin, mid);
    push_half(mid, end);

    TempChild built[kHierarchyFanout];
    for (u32 i = 0; i < bucket_count; ++i) {
        if (buckets[i].e - buckets[i].b == 1u) {
            built[i] = TempChild{/*is_leaf=*/true, order[buckets[i].b]};
        } else {
            const u32 child_node = build_temp_4way(leaves, order, buckets[i].b, buckets[i].e, temp_nodes);
            built[i] = TempChild{/*is_leaf=*/false, child_node};
        }
    }

    TempNode& node = temp_nodes[node_idx];
    node.child_count = bucket_count;
    for (u32 i = 0; i < bucket_count; ++i) node.children[i] = built[i];
    return node_idx;
}

PackedHierarchyChild make_empty_child() noexcept {
    PackedHierarchyChild c{};
    c.child_ref = kInvalidRef;
    return c;
}

void merge_node_bounds(const PackedHierarchyNode& node,
                       f32 out_lod_center[3], f32& out_lod_radius,
                       f32 out_box_center[3], f32 out_box_extent[3],
                       f32& out_max_parent_err) {
    Aabb merged_box{};
    struct Sphere { f32 c[3]; f32 r; };
    Sphere spheres[kHierarchyFanout];
    u32 n_spheres = 0;
    f32 max_err = 0.f;

    for (u32 k = 0; k < kHierarchyFanout; ++k) {
        const PackedHierarchyChild& ch = node.children[k];
        if (IsEmptyChildRef(ch.child_ref)) continue;

        merged_box.expand(ch.box_center[0] - ch.box_extent[0],
                          ch.box_center[1] - ch.box_extent[1],
                          ch.box_center[2] - ch.box_extent[2]);
        merged_box.expand(ch.box_center[0] + ch.box_extent[0],
                          ch.box_center[1] + ch.box_extent[1],
                          ch.box_center[2] + ch.box_extent[2]);

        spheres[n_spheres].c[0] = ch.lod_center[0];
        spheres[n_spheres].c[1] = ch.lod_center[1];
        spheres[n_spheres].c[2] = ch.lod_center[2];
        spheres[n_spheres].r    = ch.lod_radius;
        ++n_spheres;

        if (ch.max_parent_lod_error > max_err) max_err = ch.max_parent_lod_error;
    }

    merged_box.to_center_extent(out_box_center, out_box_extent);
    out_max_parent_err = max_err;

    if (n_spheres == 0) {
        out_lod_center[0] = out_lod_center[1] = out_lod_center[2] = 0.f;
        out_lod_radius = 0.f;
        return;
    }

    const meshopt_Bounds sb = meshopt_computeSphereBounds(
        &spheres[0].c[0], n_spheres, sizeof(Sphere),
        &spheres[0].r, sizeof(Sphere));
    out_lod_center[0] = sb.center[0];
    out_lod_center[1] = sb.center[1];
    out_lod_center[2] = sb.center[2];
    out_lod_radius    = sb.radius;

    // Enforce strict triangle-inequality containment despite float rounding.
    for (u32 i = 0; i < n_spheres; ++i) {
        const f32 dx = spheres[i].c[0] - out_lod_center[0];
        const f32 dy = spheres[i].c[1] - out_lod_center[1];
        const f32 dz = spheres[i].c[2] - out_lod_center[2];
        const f32 need = std::sqrt(dx * dx + dy * dy + dz * dz) + spheres[i].r;
        if (need > out_lod_radius) out_lod_radius = need;
    }
}

}  // namespace

bool Build4WayBvh(ClusterDagData& dag, const ProcessableMesh& mesh,
                  u32 max_leaf_clusters_per_slot) {
    dag.nodes.clear();
    if (dag.groups.empty() || dag.clusters.empty()) return false;

    const u32 leaf_cap = std::max<u32>(1u, std::min<u32>(max_leaf_clusters_per_slot, kMaxLeafClustersPerSlot));
    const u32 nv = static_cast<u32>(mesh.positions.size());

    // Step 1: build LeafRange entries from contiguous ClusterGroups.
    std::vector<LeafRange> leaves;
    leaves.reserve(dag.groups.size());

    for (u32 gi = 0; gi < dag.groups.size(); ++gi) {
        const ClusterGroupWire& g = dag.groups[gi];
        for (u32 off = 0; off < g.cluster_count; off += leaf_cap) {
            const u32 cnt = std::min<u32>(leaf_cap, g.cluster_count - off);
            LeafRange lf{};
            lf.first_cluster        = g.first_cluster + off;
            lf.cluster_count        = cnt;
            lf.group_id             = gi;
            lf.lod_center[0]        = g.lod_center[0];
            lf.lod_center[1]        = g.lod_center[1];
            lf.lod_center[2]        = g.lod_center[2];
            lf.lod_radius           = g.lod_radius;
            lf.max_parent_lod_error = g.simplified_error;

            for (u32 ci = lf.first_cluster; ci < lf.first_cluster + lf.cluster_count; ++ci) {
                const DagClusterWire& c = dag.clusters[ci];
                for (u32 vi = 0; vi < c.vertex_count; ++vi) {
                    const u32 v = dag.cluster_vertices[c.vertex_offset + vi];
                    if (v < nv) {
                        const math::v3& p = mesh.positions[v];
                        lf.box.expand(p.x, p.y, p.z);
                    }
                }
            }
            f32 ext[3];
            lf.box.to_center_extent(lf.centroid, ext);
            leaves.push_back(lf);
        }
    }

    if (leaves.empty()) return false;

    std::vector<u32> order(leaves.size());
    for (size_t i = 0; i < leaves.size(); ++i) order[i] = static_cast<u32>(i);

    // Step 2: build temporary 4-way hierarchy.
    std::vector<TempNode> temp_nodes;
    temp_nodes.reserve(leaves.size());
    const u32 temp_root = build_temp_4way(leaves, order, 0, leaves.size(), temp_nodes);

    // Step 3: BFS reorder into flat dag.nodes[] (root at index 0, siblings contiguous).
    std::vector<u32> temp_to_bfs(temp_nodes.size(), kInvalidRef);
    std::vector<u32> bfs_order;
    bfs_order.reserve(temp_nodes.size());

    std::queue<u32> q;
    temp_to_bfs[temp_root] = 0u;
    bfs_order.push_back(temp_root);
    q.push(temp_root);

    while (!q.empty()) {
        const u32 cur = q.front();
        q.pop();
        const TempNode& tn = temp_nodes[cur];
        for (u32 k = 0; k < tn.child_count; ++k) {
            if (!tn.children[k].is_leaf) {
                const u32 ch = tn.children[k].index;
                if (temp_to_bfs[ch] == kInvalidRef) {
                    temp_to_bfs[ch] = static_cast<u32>(bfs_order.size());
                    bfs_order.push_back(ch);
                    q.push(ch);
                }
            }
        }
    }

    if (bfs_order.size() > 0x00FFFFFFu || dag.clusters.size() > 0x00FFFFFFu) {
        return false; // exceeds 24-bit child_ref index range
    }

    dag.nodes.resize(bfs_order.size());
    for (u32 i = 0; i < dag.nodes.size(); ++i) {
        for (u32 k = 0; k < kHierarchyFanout; ++k) {
            dag.nodes[i].children[k] = make_empty_child();
        }
    }

    // Step 4: bottom-up (reverse BFS) bounds + max_parent_lod_error aggregation.
    for (size_t ri = bfs_order.size(); ri > 0; --ri) {
        const u32 bfs_idx = static_cast<u32>(ri - 1);
        const TempNode& tn = temp_nodes[bfs_order[bfs_idx]];
        PackedHierarchyNode& out_node = dag.nodes[bfs_idx];

        for (u32 k = 0; k < tn.child_count; ++k) {
            PackedHierarchyChild& dst = out_node.children[k];
            if (tn.children[k].is_leaf) {
                const LeafRange& lf = leaves[tn.children[k].index];
                dst.lod_center[0]        = lf.lod_center[0];
                dst.lod_center[1]        = lf.lod_center[1];
                dst.lod_center[2]        = lf.lod_center[2];
                dst.lod_radius           = lf.lod_radius;
                dst.max_parent_lod_error = lf.max_parent_lod_error;
                lf.box.to_center_extent(dst.box_center, dst.box_extent);
                dst.child_ref            = PackLeafChildRef(lf.first_cluster, lf.cluster_count);
            } else {
                const u32 child_bfs = temp_to_bfs[tn.children[k].index];
                merge_node_bounds(dag.nodes[child_bfs],
                                  dst.lod_center, dst.lod_radius,
                                  dst.box_center, dst.box_extent,
                                  dst.max_parent_lod_error);
                dst.child_ref = PackInternalChildRef(child_bfs);
            }
        }
    }

    return true;
}

// CPU simulation of UE 5.9 Adaptive Fanout (workgroup_size = 64, fanout = 4,
// max_levels_per_dispatch = 3, default thread_budget = 6144 -> 96 groups).
void Traverse4WayBvhAdaptive(const ClusterDagData& dag,
                             const f32 cam_pos[3], f32 proj_y, f32 z_near,
                             f32 error_threshold,
                             u32 thread_budget,
                             utl::vector<u32>& out_clusters,
                             u32* out_dispatches,
                             u32* out_nodes_visited) {
    out_clusters.clear();
    if (out_dispatches) *out_dispatches = 0u;
    if (out_nodes_visited) *out_nodes_visited = 0u;
    if (dag.nodes.empty()) return;

    std::vector<u32> frontier;
    std::vector<u32> next_frontier;
    frontier.push_back(0u); // root node

    u32 dispatches = 0u;
    u32 nodes_visited = 0u;

    auto eval_leaf = [&](u32 first_cluster, u32 count) {
        for (u32 ci = first_cluster; ci < first_cluster + count; ++ci) {
            const DagClusterWire& c = dag.clusters[ci];
            const ClusterGroupWire& self_g = dag.groups[c.group_id];
            const f32 parent_err = ComputeProjectedError(
                self_g.lod_center, self_g.lod_radius, self_g.simplified_error,
                cam_pos, proj_y, z_near);
            if (parent_err <= error_threshold) continue;
            if (c.refined_group_id != kInvalidRef) {
                const ClusterGroupWire& ref_g = dag.groups[c.refined_group_id];
                const f32 self_err = ComputeProjectedError(
                    ref_g.lod_center, ref_g.lod_radius, ref_g.simplified_error,
                    cam_pos, proj_y, z_near);
                if (self_err > error_threshold) continue;
            }
            out_clusters.push_back(ci);
        }
    };

    while (!frontier.empty()) {
        ++dispatches;
        const u32 frontier_n = static_cast<u32>(frontier.size());

        // Adaptive fanout depth selection (mirrors UE 5.9: fanout=4, max 3 levels/dispatch):
        //   threads_per_node = thread_budget / frontier_n
        //   >= 64 -> descend 3 levels (4^3 = 64 threads/node)
        //   >= 16 -> descend 2 levels (4^2 = 16 threads/node)
        //   else  -> descend 1 level  (4^1 = 4 threads/node)
        u32 levels_this_dispatch = 1u;
        if (thread_budget > 0u) {
            const u32 tpn = thread_budget / frontier_n;
            if (tpn >= 64u)      levels_this_dispatch = 3u;
            else if (tpn >= 16u) levels_this_dispatch = 2u;
        }

        // Simulate executing up to `levels_this_dispatch` hops inside one dispatch.
        std::vector<u32> sub_cur = std::move(frontier);
        frontier.clear();
        std::vector<u32> sub_next;

        for (u32 step = 0; step < levels_this_dispatch && !sub_cur.empty(); ++step) {
            sub_next.clear();
            for (u32 node_idx : sub_cur) {
                ++nodes_visited;
                const PackedHierarchyNode& node = dag.nodes[node_idx];
                for (u32 k = 0; k < kHierarchyFanout; ++k) {
                    const PackedHierarchyChild& ch = node.children[k];
                    if (IsEmptyChildRef(ch.child_ref)) continue;

                    // Conservative top-down LOD pruning.
                    const f32 max_err = ComputeProjectedError(
                        ch.lod_center, ch.lod_radius, ch.max_parent_lod_error,
                        cam_pos, proj_y, z_near);
                    if (max_err <= error_threshold) continue;

                    if (IsLeafChildRef(ch.child_ref)) {
                        eval_leaf(ChildRefIndex(ch.child_ref), LeafChildRefCount(ch.child_ref));
                    } else {
                        sub_next.push_back(ChildRefIndex(ch.child_ref));
                    }
                }
            }
            sub_cur.swap(sub_next);
        }

        next_frontier = std::move(sub_cur);
        frontier.swap(next_frontier);
    }

    if (out_dispatches) *out_dispatches = dispatches;
    if (out_nodes_visited) *out_nodes_visited = nodes_visited;
}

void Traverse4WayBvhOrtho(const ClusterDagData& dag,
                          f32 world_units_per_texel,
                          f32 texel_error_threshold,
                          u32 thread_budget,
                          utl::vector<u32>& out_clusters,
                          u32* out_dispatches,
                          u32* out_nodes_visited) {
    out_clusters.clear();
    if (out_dispatches) *out_dispatches = 0u;
    if (out_nodes_visited) *out_nodes_visited = 0u;
    if (dag.nodes.empty()) return;

    std::vector<u32> frontier;
    std::vector<u32> next_frontier;
    frontier.push_back(0u);

    u32 dispatches = 0u;
    u32 nodes_visited = 0u;

    auto eval_leaf = [&](u32 first_cluster, u32 count) {
        for (u32 ci = first_cluster; ci < first_cluster + count; ++ci) {
            const DagClusterWire& c = dag.clusters[ci];
            const ClusterGroupWire& self_g = dag.groups[c.group_id];
            const f32 parent_err = ComputeOrthoProjectedError(
                self_g.simplified_error, world_units_per_texel);
            if (parent_err <= texel_error_threshold) continue;
            if (c.refined_group_id != kInvalidRef) {
                const ClusterGroupWire& ref_g = dag.groups[c.refined_group_id];
                const f32 self_err = ComputeOrthoProjectedError(
                    ref_g.simplified_error, world_units_per_texel);
                if (self_err > texel_error_threshold) continue;
            }
            out_clusters.push_back(ci);
        }
    };

    while (!frontier.empty()) {
        ++dispatches;
        const u32 frontier_n = static_cast<u32>(frontier.size());
        u32 levels_this_dispatch = 1u;
        if (thread_budget > 0u) {
            const u32 tpn = thread_budget / frontier_n;
            if (tpn >= 64u)      levels_this_dispatch = 3u;
            else if (tpn >= 16u) levels_this_dispatch = 2u;
        }

        std::vector<u32> sub_cur = std::move(frontier);
        frontier.clear();
        std::vector<u32> sub_next;

        for (u32 step = 0; step < levels_this_dispatch && !sub_cur.empty(); ++step) {
            sub_next.clear();
            for (u32 node_idx : sub_cur) {
                ++nodes_visited;
                const PackedHierarchyNode& node = dag.nodes[node_idx];
                for (u32 k = 0; k < kHierarchyFanout; ++k) {
                    const PackedHierarchyChild& ch = node.children[k];
                    if (IsEmptyChildRef(ch.child_ref)) continue;

                    const f32 max_err = ComputeOrthoProjectedError(
                        ch.max_parent_lod_error, world_units_per_texel);
                    if (max_err <= texel_error_threshold) continue;

                    if (IsLeafChildRef(ch.child_ref)) {
                        eval_leaf(ChildRefIndex(ch.child_ref), LeafChildRefCount(ch.child_ref));
                    } else {
                        sub_next.push_back(ChildRefIndex(ch.child_ref));
                    }
                }
            }
            sub_cur.swap(sub_next);
        }

        next_frontier = std::move(sub_cur);
        frontier.swap(next_frontier);
    }

    if (out_dispatches) *out_dispatches = dispatches;
    if (out_nodes_visited) *out_nodes_visited = nodes_visited;
}

}  // namespace prism::tools::cluster_dag

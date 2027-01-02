#include "ClusterDag.h"

#include "meshoptimizer.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
#include <vector>

namespace prism::tools::cluster_dag {
namespace {

struct LodBounds {
    f32 center[3]{0.f, 0.f, 0.f};
    f32 radius{0.f};
    f32 error{0.f};
};

struct BuildCluster {
    u32              material_slot{};
    u32              vertex_count{0};
    std::vector<u32> indices;        // triangle list referencing mesh positions
    int              refined{-1};    // finer group id, or -1 for original leaf geometry
    bool             sloppy{false};  // produced by sloppy fallback
    LodBounds        lod_bounds{};   // monotonic sphere + error for DAG cut
};

LodBounds compute_cluster_lod_bounds(const ProcessableMesh& mesh,
                                     const std::vector<u32>& indices,
                                     f32 error) {
    meshopt_Bounds b = meshopt_computeClusterBounds(
        indices.data(), indices.size(),
        reinterpret_cast<const f32*>(mesh.positions.data()),
        mesh.positions.size(), sizeof(math::v3));
    LodBounds out{};
    out.center[0] = b.center[0];
    out.center[1] = b.center[1];
    out.center[2] = b.center[2];
    out.radius    = b.radius;
    out.error     = error;
    return out;
}

// Conservative enclosing sphere merge with explicit radius clamping so
// floating-point drift never violates sphere containment:
//   dist(merged.center, child.center) + child.radius <= merged.radius.
LodBounds merge_group_lod_bounds(const std::vector<BuildCluster>& clusters,
                                 const std::vector<int>& group) {
    std::vector<LodBounds> src(group.size());
    for (size_t i = 0; i < group.size(); ++i) {
        src[i] = clusters[group[i]].lod_bounds;
    }

    meshopt_Bounds merged = meshopt_computeSphereBounds(
        &src[0].center[0], src.size(), sizeof(LodBounds),
        &src[0].radius, sizeof(LodBounds));

    LodBounds out{};
    out.center[0] = merged.center[0];
    out.center[1] = merged.center[1];
    out.center[2] = merged.center[2];
    out.radius    = merged.radius;
    out.error     = 0.f;

    for (size_t i = 0; i < src.size(); ++i) {
        const f32 dx = src[i].center[0] - out.center[0];
        const f32 dy = src[i].center[1] - out.center[1];
        const f32 dz = src[i].center[2] - out.center[2];
        const f32 need = std::sqrt(dx * dx + dy * dy + dz * dz) + src[i].radius;
        if (need > out.radius) out.radius = need;
        out.error = std::max(out.error, src[i].error);
    }
    return out;
}

std::vector<BuildCluster> clusterize_triangles(const Params& params,
                                               const ProcessableMesh& mesh,
                                               const u32* indices,
                                               size_t index_count) {
    if (index_count < 3) return {};

    const size_t min_tris = std::max<size_t>(1, std::min<size_t>(params.min_triangles, params.max_triangles));
    const size_t max_meshlets = meshopt_buildMeshletsBound(
        index_count, params.max_vertices, min_tris);
    if (max_meshlets == 0) return {};

    std::vector<meshopt_Meshlet> raw_meshlets(max_meshlets);
    std::vector<u32>             raw_vertices(index_count);
    std::vector<u8>              raw_triangles(index_count);

    size_t count = 0;
    if (params.cluster_spatial) {
        count = meshopt_buildMeshletsSpatial(
            raw_meshlets.data(), raw_vertices.data(), raw_triangles.data(),
            indices, index_count,
            reinterpret_cast<const f32*>(mesh.positions.data()),
            mesh.positions.size(), sizeof(math::v3),
            params.max_vertices, min_tris, params.max_triangles,
            params.cluster_fill_weight);
    } else {
        count = meshopt_buildMeshletsFlex(
            raw_meshlets.data(), raw_vertices.data(), raw_triangles.data(),
            indices, index_count,
            reinterpret_cast<const f32*>(mesh.positions.data()),
            mesh.positions.size(), sizeof(math::v3),
            params.max_vertices, min_tris, params.max_triangles,
            0.f, params.cluster_split_factor);
    }
    raw_meshlets.resize(count);

    std::vector<BuildCluster> out(count);
    for (size_t i = 0; i < count; ++i) {
        const meshopt_Meshlet& ml = raw_meshlets[i];
        if (params.optimize_clusters) {
            meshopt_optimizeMeshlet(
                &raw_vertices[ml.vertex_offset],
                &raw_triangles[ml.triangle_offset],
                ml.triangle_count, ml.vertex_count);
        }
        out[i].vertex_count = ml.vertex_count;
        out[i].indices.resize(static_cast<size_t>(ml.triangle_count) * 3u);
        for (size_t j = 0; j < out[i].indices.size(); ++j) {
            out[i].indices[j] = raw_vertices[ml.vertex_offset + raw_triangles[ml.triangle_offset + j]];
        }
    }
    return out;
}

std::vector<std::vector<int>> partition_pending(const Params& params,
                                                const ProcessableMesh& mesh,
                                                const std::vector<BuildCluster>& clusters,
                                                const std::vector<int>& pending,
                                                const std::vector<u32>& pos_remap) {
    if (pending.size() <= params.partition_size) {
        return {pending};
    }

    size_t total_indices = 0;
    for (int cid : pending) total_indices += clusters[cid].indices.size();

    std::vector<u32> cluster_indices;
    cluster_indices.reserve(total_indices);
    std::vector<u32> cluster_counts(pending.size());

    for (size_t i = 0; i < pending.size(); ++i) {
        const auto& c = clusters[pending[i]];
        cluster_counts[i] = static_cast<u32>(c.indices.size());
        for (u32 v : c.indices) {
            cluster_indices.push_back(pos_remap[v]);
        }
    }

    std::vector<u32> cluster_part(pending.size());
    const size_t part_count = meshopt_partitionClusters(
        cluster_part.data(),
        cluster_indices.data(), cluster_indices.size(),
        cluster_counts.data(), cluster_counts.size(),
        params.partition_spatial ? reinterpret_cast<const f32*>(mesh.positions.data()) : nullptr,
        pos_remap.size(), sizeof(math::v3),
        params.partition_size);

    std::vector<std::vector<int>> partitions(part_count);
    for (size_t i = 0; i < part_count; ++i) {
        partitions[i].reserve(params.partition_size + params.partition_size / 3u + 1u);
    }

    std::vector<u32> part_remap;
    if (params.partition_sort && part_count > 1) {
        std::vector<f32> part_points(part_count * 3u, 0.f);
        for (size_t i = 0; i < pending.size(); ++i) {
            std::memcpy(&part_points[cluster_part[i] * 3u],
                        clusters[pending[i]].lod_bounds.center, sizeof(f32) * 3u);
        }
        part_remap.resize(part_count);
        meshopt_spatialSortRemap(part_remap.data(), part_points.data(), part_count, sizeof(f32) * 3u);
    }

    for (size_t i = 0; i < pending.size(); ++i) {
        const u32 p = part_remap.empty() ? cluster_part[i] : part_remap[cluster_part[i]];
        partitions[p].push_back(pending[i]);
    }
    return partitions;
}

// Mark every position-welded vertex referenced by >=2 distinct groups with
// meshopt_SimplifyVertex_Lock, preserving meshopt_SimplifyVertex_Protect on
// interior UV seams.
void lock_group_boundaries(std::vector<u8>& locks,
                           const std::vector<std::vector<int>>& groups,
                           const std::vector<BuildCluster>& clusters,
                           const std::vector<u32>& pos_remap) {
    for (u8& lk : locks) {
        lk &= static_cast<u8>(~((1u << 0) | (1u << 7)));
    }

    for (const auto& grp : groups) {
        for (int cid : grp) {
            for (u32 v : clusters[cid].indices) {
                const u32 r = pos_remap[v];
                locks[r] |= static_cast<u8>(locks[r] >> 7);
            }
        }
        for (int cid : grp) {
            for (u32 v : clusters[cid].indices) {
                const u32 r = pos_remap[v];
                locks[r] |= static_cast<u8>(1u << 7);
            }
        }
    }

    for (size_t i = 0; i < locks.size(); ++i) {
        const u32 r = pos_remap[i];
        locks[i] = static_cast<u8>((locks[r] & meshopt_SimplifyVertex_Lock) |
                                   (locks[i] & meshopt_SimplifyVertex_Protect));
    }
}

struct SloppyVertex {
    f32 x, y, z;
    u32 id;
};

void simplify_sloppy_subset(std::vector<u32>& lod,
                            const ProcessableMesh& mesh,
                            const std::vector<u32>& indices,
                            const std::vector<u8>& locks,
                            size_t target_count,
                            f32* out_error) {
    std::vector<SloppyVertex> subset(indices.size());
    std::vector<u8> subset_locks(indices.size());
    lod.resize(indices.size());

    for (size_t i = 0; i < indices.size(); ++i) {
        const u32 v = indices[i];
        subset[i] = SloppyVertex{
            mesh.positions[v].x, mesh.positions[v].y, mesh.positions[v].z, v};
        subset_locks[i] = locks[v];
        lod[i] = static_cast<u32>(i);
    }

    const size_t n = meshopt_simplifySloppy(
        lod.data(), lod.data(), lod.size(),
        &subset[0].x, subset.size(), sizeof(SloppyVertex),
        subset_locks.data(), target_count, FLT_MAX, out_error);
    lod.resize(n);

    *out_error *= meshopt_simplifyScale(&subset[0].x, subset.size(), sizeof(SloppyVertex));
    for (u32& idx : lod) {
        idx = subset[idx].id;
    }
}

struct SimplifyAttrs {
    std::vector<f32> data;
    std::vector<f32> weights;
    size_t           stride_floats{0};
    u32              protect_mask{0};
};

SimplifyAttrs build_simplify_attributes(const ProcessableMesh& mesh, const Params& params) {
    SimplifyAttrs attrs{};
    const size_t nv = mesh.positions.size();
    const bool has_normals = mesh.normals.size() == nv;
    const UVSet* tex_uv = find_uv_set(mesh, UVSetPurpose::Texture);
    const bool has_uv = tex_uv && tex_uv->coords.size() == nv;

    if (!has_normals && !has_uv) return attrs;

    const size_t n_floats = (has_normals ? 3u : 0u) + (has_uv ? 2u : 0u);
    attrs.stride_floats = n_floats;
    attrs.data.resize(nv * n_floats, 0.f);

    if (has_normals) {
        attrs.weights.push_back(params.normal_attribute_weight);
        attrs.weights.push_back(params.normal_attribute_weight);
        attrs.weights.push_back(params.normal_attribute_weight);
    }
    const size_t uv_col = has_normals ? 3u : 0u;
    if (has_uv) {
        // Protect UV seam discontinuities in permissive mode without biasing
        // geometric collapse error by arbitrary UV tiling scale.
        attrs.protect_mask = (1u << uv_col) | (1u << (uv_col + 1u));
    }

    for (size_t i = 0; i < nv; ++i) {
        f32* row = &attrs.data[i * n_floats];
        if (has_normals) {
            row[0] = mesh.normals[i].x;
            row[1] = mesh.normals[i].y;
            row[2] = mesh.normals[i].z;
        }
        if (has_uv) {
            row[uv_col + 0] = tex_uv->coords[i].x;
            row[uv_col + 1] = tex_uv->coords[i].y;
        }
    }
    return attrs;
}

std::vector<u32> simplify_group(const Params& params,
                                const ProcessableMesh& mesh,
                                const SimplifyAttrs& attrs,
                                const std::vector<u32>& indices,
                                const std::vector<u8>& locks,
                                size_t target_count,
                                f32* out_error,
                                bool* out_used_sloppy, bool preserve_borders) {
    *out_error = 0.f;
    *out_used_sloppy = false;
    if (target_count >= indices.size()) return indices;

    std::vector<u32> lod(indices.size());
    const unsigned int base_opts =
        (preserve_borders ? meshopt_SimplifyLockBorder : 0u) |
        meshopt_SimplifySparse |
        meshopt_SimplifyErrorAbsolute |
        (params.simplify_permissive ? meshopt_SimplifyPermissive : 0u) |
        (params.simplify_regularize ? meshopt_SimplifyRegularize : 0u);

    const f32* attr_ptr = attrs.weights.empty() ? nullptr : attrs.data.data();
    const size_t attr_stride = attrs.stride_floats * sizeof(f32);
    const f32* weight_ptr = attrs.weights.empty() ? nullptr : attrs.weights.data();
    const size_t attr_count = attrs.weights.size();

    lod.resize(meshopt_simplifyWithAttributes(
        lod.data(), indices.data(), indices.size(),
        reinterpret_cast<const f32*>(mesh.positions.data()),
        mesh.positions.size(), sizeof(math::v3),
        attr_ptr, attr_stride, weight_ptr, attr_count,
        locks.data(), target_count, FLT_MAX, base_opts, out_error));

    if (lod.size() > target_count && params.simplify_fallback_permissive && !params.simplify_permissive) {
        lod.resize(indices.size());
        lod.resize(meshopt_simplifyWithAttributes(
            lod.data(), indices.data(), indices.size(),
            reinterpret_cast<const f32*>(mesh.positions.data()),
            mesh.positions.size(), sizeof(math::v3),
            attr_ptr, attr_stride, weight_ptr, attr_count,
            locks.data(), target_count, FLT_MAX, base_opts | meshopt_SimplifyPermissive, out_error));
    }

    if (!preserve_borders && lod.size() > target_count && params.simplify_fallback_sloppy) {
        simplify_sloppy_subset(lod, mesh, indices, locks, target_count, out_error);
        *out_error *= params.simplify_error_factor_sloppy;
        *out_used_sloppy = true;
    }

    return lod;
}

// Emit one finalized ClusterGroup + its clusters contiguously into `out`.
// Returns the emitted group index.
u32 emit_group(const ProcessableMesh& mesh,
               const std::vector<BuildCluster>& pool,
               const std::vector<int>& group_cluster_ids,
               const LodBounds& simplified_bounds,
               u32 depth,
               bool is_terminal,
               ClusterDagData& out) {
    const u32 group_id = static_cast<u32>(out.groups.size());
    const u32 first_cluster = static_cast<u32>(out.clusters.size());

    std::vector<u32> local_verts;
    std::vector<u8>  local_tris;

    for (int cid : group_cluster_ids) {
        const BuildCluster& src = pool[cid];
        const size_t idx_count = src.indices.size();
        const u32 tri_count = static_cast<u32>(idx_count / 3u);

        local_verts.resize(idx_count);
        local_tris.resize(idx_count);
        const u32 unique_verts = static_cast<u32>(
            meshopt_extractMeshletIndices(local_verts.data(), local_tris.data(),
                                          src.indices.data(), idx_count));

        // 4-byte align triangle offset for fast GPU u32-word unpacking.
        while ((out.cluster_triangles.size() & 3u) != 0u) {
            out.cluster_triangles.push_back(0u);
        }

        const u32 v_off = static_cast<u32>(out.cluster_vertices.size());
        const u32 t_off = static_cast<u32>(out.cluster_triangles.size());

        for (u32 vi = 0; vi < unique_verts; ++vi) {
            out.cluster_vertices.push_back(local_verts[vi]);
        }
        for (size_t ti = 0; ti < idx_count; ++ti) {
            out.cluster_triangles.push_back(local_tris[ti]);
        }

        const meshopt_Bounds mb = meshopt_computeMeshletBounds(
            local_verts.data(), local_tris.data(), tri_count,
            reinterpret_cast<const f32*>(mesh.positions.data()),
            mesh.positions.size(), sizeof(math::v3));

        DagClusterWire wire{};
        wire.vertex_offset    = v_off;
        wire.triangle_offset  = t_off;
        wire.vertex_count     = unique_verts;
        wire.triangle_count   = tri_count;
        wire.group_id         = group_id;
        wire.refined_group_id = (src.refined < 0) ? kInvalidRef : static_cast<u32>(src.refined);
        wire.material_slot    = src.material_slot;
        const u32 bucket      = ComputeTriBucket(tri_count);
        wire.flags            = (src.refined < 0 ? kClusterFlagLeaf : 0u) |
                                (is_terminal ? kClusterFlagTerminal : 0u) |
                                (src.sloppy ? kClusterFlagSloppyFallback : 0u) |
                                ((bucket << kClusterTriBucketShift) & kClusterTriBucketMask);
        ++out.tri_bucket_counts[bucket];
        wire.bounds_center[0] = mb.center[0];
        wire.bounds_center[1] = mb.center[1];
        wire.bounds_center[2] = mb.center[2];
        wire.bounds_radius    = mb.radius;
        wire.cone_apex[0]     = mb.cone_apex[0];
        wire.cone_apex[1]     = mb.cone_apex[1];
        wire.cone_apex[2]     = mb.cone_apex[2];
        wire.cone_cutoff      = mb.cone_cutoff;
        wire.cone_axis[0]     = mb.cone_axis[0];
        wire.cone_axis[1]     = mb.cone_axis[1];
        wire.cone_axis[2]     = mb.cone_axis[2];
        wire.page_hint        = group_id + 1u;

        out.clusters.push_back(wire);
    }

    ClusterGroupWire g{};
    g.lod_center[0]    = simplified_bounds.center[0];
    g.lod_center[1]    = simplified_bounds.center[1];
    g.lod_center[2]    = simplified_bounds.center[2];
    g.lod_radius       = simplified_bounds.radius;
    g.simplified_error = simplified_bounds.error;
    g.depth            = depth;
    g.first_cluster    = first_cluster;
    g.cluster_count    = static_cast<u32>(group_cluster_ids.size());
    out.groups.push_back(g);

    return group_id;
}

}  // namespace

f32 ComputeProjectedError(const f32 center[3], f32 radius, f32 error,
                          const f32 cam_pos[3], f32 proj_y, f32 z_near) noexcept {
    if (error >= FLT_MAX * 0.5f) return FLT_MAX;
    if (error <= 0.f) return 0.f;
    const f32 dx = center[0] - cam_pos[0];
    const f32 dy = center[1] - cam_pos[1];
    const f32 dz = center[2] - cam_pos[2];
    const f32 dist = std::sqrt(dx * dx + dy * dy + dz * dz) - radius;
    const f32 denom = dist > z_near ? dist : z_near;
    return (error / denom) * (proj_y * 0.5f);
}

f32 ComputeOrthoProjectedError(f32 error, f32 world_units_per_texel) noexcept {
    if (error >= FLT_MAX * 0.5f) return FLT_MAX;
    if (error <= 0.f) return 0.f;
    const f32 denom = world_units_per_texel > 1e-7f ? world_units_per_texel : 1e-7f;
    return error / denom;
}

bool Run(const ProcessableMesh& m, const Params& params,
         ClusterDagData& out,
         utl::vector<ErrorReport>& errors,
         const std::vector<u32>& triangle_slots) {
    out = ClusterDagData{};

    if (m.positions.empty() || m.indices.size() < 3u) {
        ErrorReport r{Severity::Warning, "cluster_dag.empty_input",
                      "cluster_dag: empty input mesh, skipping", "cluster_dag"};
        errors.push_back(std::move(r));
        return false;
    }
    if (params.max_vertices < 3u || params.max_vertices > 256u ||
        params.max_triangles == 0u || params.max_triangles > kTriBucketMaxTris[kTriBucketCount - 1] ||
        params.partition_size < 2u) {
        ErrorReport r{Severity::Error, "cluster_dag.invalid_params",
                      "cluster_dag: invalid cluster/partition caps", "cluster_dag"};
        errors.push_back(std::move(r));
        return false;
    }

    const bool multi = !triangle_slots.empty();
    if (multi && (m.indices.size() % 3 || triangle_slots.size() != m.indices.size() / 3 ||
                  std::find(triangle_slots.begin(), triangle_slots.end(), u32_invalid_id) != triangle_slots.end())) {
        errors.push_back({Severity::Error, "cluster_dag.material_slots",
                          "Expected a material key for every source triangle", "cluster_dag"});
        return false;
    }
    std::map<u32, std::vector<u32>> by_material;
    // Filter any OOB triangles defensively so meshopt never reads past positions.
    const u32 nv = static_cast<u32>(m.positions.size());
    std::vector<u32> clean_indices;
    clean_indices.reserve(m.indices.size());
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        const u32 a = m.indices[i + 0];
        const u32 b = m.indices[i + 1];
        const u32 c = m.indices[i + 2];
        if (a < nv && b < nv && c < nv && a != b && b != c && a != c) {
            clean_indices.push_back(a);
            clean_indices.push_back(b);
            clean_indices.push_back(c);
            if (multi) {
                auto& part = by_material[triangle_slots[i / 3]];
                part.insert(part.end(), {a, b, c});
            }
        }
    }
    if (clean_indices.empty()) {
        ErrorReport r{Severity::Warning, "cluster_dag.no_valid_triangles",
                      "cluster_dag: no valid non-degenerate triangles, skipping", "cluster_dag"};
        errors.push_back(std::move(r));
        return false;
    }

    // Position-only canonical remap (welds co-located vertices across UV/normal seams).
    std::vector<u32> pos_remap(nv);
    meshopt_generatePositionRemap(
        pos_remap.data(),
        reinterpret_cast<const f32*>(m.positions.data()),
        nv, sizeof(math::v3));

    const SimplifyAttrs attrs = build_simplify_attributes(m, params);
    std::vector<u8> locks(nv, 0u);
    if (attrs.protect_mask != 0u && attrs.stride_floats > 0u) {
        for (u32 i = 0; i < nv; ++i) {
            const u32 r = pos_remap[i];
            if (r == i) continue;
            for (size_t col = 0; col < attrs.stride_floats; ++col) {
                if ((attrs.protect_mask & (1u << col)) != 0u &&
                    attrs.data[i * attrs.stride_floats + col] !=
                    attrs.data[r * attrs.stride_floats + col]) {
                    locks[i] |= meshopt_SimplifyVertex_Protect;
                    break;
                }
            }
        }
    }

    // Step 1: initial leaf clusterization.
    std::vector<BuildCluster> pool;
    std::vector<u32> seam_vertices;
    if (!multi) {
        pool = clusterize_triangles(params, m, clean_indices.data(), clean_indices.size());
        for (auto& c : pool) c.material_slot = m.material_idx == u32_invalid_id ? 0u : m.material_idx;
    } else {
        // Never let a leaf span two materials. Mark both sides of welded
        // seams, including when one side becomes terminal before its peer.
        std::vector<u32> owner(nv, u32_invalid_id);
        std::vector<bool> seam(nv);
        for (const auto& [key, indices] : by_material) {
            for (u32 v : indices) {
                const u32 r = pos_remap[v];
                if (owner[r] == u32_invalid_id) owner[r] = key;
                if (owner[r] != key) seam[r] = true;
            }
            auto part = clusterize_triangles(params, m, indices.data(), indices.size());
            if (part.empty()) return false;
            for (auto& c : part) {
                c.material_slot = key;
                pool.push_back(std::move(c));
            }
        }
        for (u32 i = 0; i < nv; ++i)
            if (seam[pos_remap[i]]) seam_vertices.push_back(i);
    }
    if (pool.empty()) {
        ErrorReport r{Severity::Error, "cluster_dag.leaf_clusterize_failed",
                      "cluster_dag: initial leaf clusterization returned 0 clusters",
                      "cluster_dag"};
        errors.push_back(std::move(r));
        return false;
    }

    for (auto& c : pool) {
        c.lod_bounds = compute_cluster_lod_bounds(m, c.indices, 0.f);
    }

    std::vector<int> pending(pool.size());
    for (size_t i = 0; i < pool.size(); ++i) pending[i] = static_cast<int>(i);

    u32 depth = 0u;
    while (pending.size() > 1u) {
        auto groups = partition_pending(params, m, pool, pending, pos_remap);
        pending.clear();

        if (multi) {
            std::vector<std::vector<int>> split;
            for (const auto& grp : groups) {
                std::map<u32, std::vector<int>> parts;
                for (int cid : grp) parts[pool[cid].material_slot].push_back(cid);
                for (auto& part : parts) split.push_back(std::move(part.second));
            }
            groups.swap(split);
        }
        lock_group_boundaries(locks, groups, pool, pos_remap);
        for (u32 v : seam_vertices) locks[v] |= meshopt_SimplifyVertex_Lock;

        for (const auto& grp : groups) {
            std::vector<u32> merged;
            size_t merged_count = 0;
            for (int cid : grp) merged_count += pool[cid].indices.size();
            merged.reserve(merged_count);
            for (int cid : grp) {
                merged.insert(merged.end(), pool[cid].indices.begin(), pool[cid].indices.end());
            }

            const size_t target_tris = std::max<size_t>(
                1u, static_cast<size_t>((merged.size() / 3u) * params.simplify_ratio));
            const size_t target_indices = target_tris * 3u;

            // Enforce conservative sphere & error monotonicity before simplification.
            LodBounds group_bounds = merge_group_lod_bounds(pool, grp);

            f32 raw_error = 0.f;
            bool used_sloppy = false;
            std::vector<u32> simplified = simplify_group(
                params, m, attrs, merged, locks, target_indices, &raw_error, &used_sloppy, multi);

            if (simplified.size() < 3u ||
                static_cast<f32>(simplified.size()) > static_cast<f32>(merged.size()) * params.simplify_threshold) {
                // Terminal (stuck) group: render at arbitrarily coarse distance.
                group_bounds.error = FLT_MAX;
                emit_group(m, pool, grp, group_bounds, depth, /*is_terminal=*/true, out);
                for (int cid : grp) std::vector<u32>().swap(pool[cid].indices);
                continue;
            }

            const f32 prev_err = group_bounds.error;
            group_bounds.error = std::max(prev_err * params.simplify_error_merge_previous, raw_error)
                               + raw_error * params.simplify_error_merge_additive;
            if (group_bounds.error < prev_err) group_bounds.error = prev_err;

            const u32 refined_group_id = emit_group(
                m, pool, grp, group_bounds, depth, /*is_terminal=*/false, out);

            for (int cid : grp) std::vector<u32>().swap(pool[cid].indices);

            std::vector<BuildCluster> parent_clusters = clusterize_triangles(
                params, m, simplified.data(), simplified.size());

            if (parent_clusters.empty()) {
                // Defensive: promote already-emitted group to terminal so cut never drops geometry.
                out.groups[refined_group_id].simplified_error = FLT_MAX;
                const u32 fc = out.groups[refined_group_id].first_cluster;
                const u32 cc = out.groups[refined_group_id].cluster_count;
                for (u32 k = 0; k < cc; ++k) out.clusters[fc + k].flags |= kClusterFlagTerminal;
                continue;
            }

            for (auto& pc : parent_clusters) {
                pc.material_slot = pool[grp.front()].material_slot;
                pc.refined    = static_cast<int>(refined_group_id);
                pc.sloppy     = used_sloppy;
                pc.lod_bounds = group_bounds;  // inherit conservative monotonic bounds
                pool.push_back(std::move(pc));
                pending.push_back(static_cast<int>(pool.size() - 1u));
            }
        }

        ++depth;
    }

    if (!pending.empty()) {
        // Single root cluster remaining: emit final terminal group.
        LodBounds root_bounds = merge_group_lod_bounds(pool, pending);
        root_bounds.error = FLT_MAX;
        emit_group(m, pool, pending, root_bounds, depth, /*is_terminal=*/true, out);
        ++depth;
    }

    // Pad triangle buffer tail to 4 bytes.
    while ((out.cluster_triangles.size() & 3u) != 0u) {
        out.cluster_triangles.push_back(0u);
    }

    out.max_depth = depth;
    out.flags = kDagBuildFlagGroupPages | (params.cluster_spatial ? kDagBuildFlagSpatial : 0u) |
                (params.simplify_regularize ? kDagBuildFlagRegularize : 0u);

    // Compute authoritative mesh local AABB + FNV-1a64 geometry digest so
    // runtime culling, BLAS, and CardBake can reuse offline bounds/versions.
    {
        f32 lo[3] = { FLT_MAX,  FLT_MAX,  FLT_MAX};
        f32 hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        for (const auto& p : m.positions) {
            if (p.x < lo[0]) lo[0] = p.x;
            if (p.y < lo[1]) lo[1] = p.y;
            if (p.z < lo[2]) lo[2] = p.z;
            if (p.x > hi[0]) hi[0] = p.x;
            if (p.y > hi[1]) hi[1] = p.y;
            if (p.z > hi[2]) hi[2] = p.z;
        }
        for (int k = 0; k < 3; ++k) {
            out.mesh_aabb_min[k] = lo[k];
            out.mesh_aabb_max[k] = hi[k];
        }

        auto fnv1a = [](const void* data, size_t bytes, u64 h) -> u64 {
            const u8* p = static_cast<const u8*>(data);
            for (size_t i = 0; i < bytes; ++i) {
                h ^= static_cast<u64>(p[i]);
                h *= 1099511628211ull;
            }
            return h;
        };
        u64 h = 14695981039346656037ull;
        const u32 idx_count = static_cast<u32>(clean_indices.size());
        h = fnv1a(&nv, sizeof(u32), h);
        h = fnv1a(&idx_count, sizeof(u32), h);
        h = fnv1a(m.positions.data(), m.positions.size() * sizeof(math::v3), h);
        h = fnv1a(clean_indices.data(), clean_indices.size() * sizeof(u32), h);
        out.geometry_digest = h;
    }

    if (!Build4WayBvh(out, m, params.max_leaf_clusters_per_slot)) {
        ErrorReport r{Severity::Error, "cluster_dag.bvh_failed",
                      "cluster_dag: failed to build 4-way BVH", "cluster_dag"};
        errors.push_back(std::move(r));
        out = ClusterDagData{};
        return false;
    }

    ErrorReport ok{
        Severity::Info, "cluster_dag.ok",
        "cluster_dag: built " + std::to_string(out.clusters.size()) +
        " clusters in " + std::to_string(out.groups.size()) + " groups (" +
        std::to_string(out.max_depth) + " levels, " +
        std::to_string(out.nodes.size()) + " 4-way BVH nodes)",
        "cluster_dag"};
    errors.push_back(std::move(ok));
    return true;
}

void ExtractDagCutLinear(const ClusterDagData& dag,
                         const f32 cam_pos[3], f32 proj_y, f32 z_near,
                         f32 error_threshold,
                         utl::vector<u32>& out_clusters) {
    out_clusters.clear();
    const u32 n = static_cast<u32>(dag.clusters.size());
    for (u32 ci = 0; ci < n; ++ci) {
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
}

}  // namespace prism::tools::cluster_dag

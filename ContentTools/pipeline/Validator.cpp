#include "Validator.h"
#include "SceneBlobReader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace prism::tools::pipeline {
namespace {

bool is_zero_bounds(const mesh::meshlet& m) {
    if (m.radius <= 0.f || !std::isfinite(m.radius)) return true;
    if (m.center[0] == 0.f && m.center[1] == 0.f && m.center[2] == 0.f) {
        // Not necessarily invalid but worth flagging if many meshlets cluster at origin.
        return false;  // we accept origin-centered meshlets
    }
    return false;
}

void validate_meshlet(const mesh::meshlet& m, u32 meshlet_vertex_count,
                      u32 meshlet_triangle_count,
                      ValidationReport& report,
                      utl::vector<ErrorReport>& errors,
                      const std::string& mesh_name, u32 meshlet_idx) {
    const std::string loc = mesh_name + "[" + std::to_string(meshlet_idx) + "]";

    if (m.vertex_count > kRuntimeMaxMeshletVertices) {
        ++report.meshlets_over_vertex_cap;
        ++report.total_errors;
        errors.emplace_back(ErrorReport{Severity::Error, "validate.over_vertex_cap",
            "validate: " + loc + " vertex_count " + std::to_string(m.vertex_count) +
            " > " + std::to_string(kRuntimeMaxMeshletVertices), "validate"});
    }
    if (m.triangle_count > kRuntimeMaxMeshletTriangles) {
        ++report.meshlets_over_triangle_cap;
        ++report.total_errors;
        errors.emplace_back(ErrorReport{Severity::Error, "validate.over_triangle_cap",
            "validate: " + loc + " triangle_count " + std::to_string(m.triangle_count) +
            " > " + std::to_string(kRuntimeMaxMeshletTriangles), "validate"});
    }

    // Offset bounds: meshlet's vertex/triangle window must fit within the
    // mesh-global meshlet_vertices/meshlet_triangles arrays.
    if (m.vertex_offset + m.vertex_count > meshlet_vertex_count) {
        ++report.meshlets_invalid_offsets;
        ++report.total_errors;
        errors.emplace_back(ErrorReport{Severity::Error, "validate.bad_vertex_offset",
            "validate: " + loc + " vertex window out of bounds", "validate"});
    }
    // Triangle byte length is exactly triangle_count*3 — Geometry.cpp's
    // process_meshlets:280 packs triangles with no inter-meshlet padding.
    const u32 tri_bytes = m.triangle_count * 3u;
    if (m.triangle_offset + tri_bytes > meshlet_triangle_count) {
        ++report.meshlets_invalid_offsets;
        ++report.total_errors;
        errors.emplace_back(ErrorReport{Severity::Error, "validate.bad_triangle_offset",
            "validate: " + loc + " triangle window out of bounds", "validate"});
    }

    // Triangle indices (local to meshlet's vertex window) must be < vertex_count.
    // We can't check this here without the raw triangle bytes — see
    // ValidateMeshletsFull in a future revision.
    if (m.vertex_count == 0 || m.triangle_count == 0) {
        ++report.meshlets_invalid_offsets;
        ++report.total_warnings;
        errors.emplace_back(ErrorReport{Severity::Warning, "validate.empty_meshlet",
            "validate: " + loc + " empty meshlet (vertex_count=0 || triangle_count=0)",
            "validate"});
    }

    if (is_zero_bounds(m)) {
        ++report.meshlets_zero_bounds;
        ++report.total_errors;
        errors.emplace_back(ErrorReport{Severity::Error, "validate.zero_bounds",
            "validate: " + loc + " radius<=0 or non-finite", "validate"});
    }
}

// Mesh names and preceding sections are byte-packed, so the CDAG tables
// in a zero-copy scene view need not be naturally aligned.
template <class T>
T read_dag_entry(const T* table, u32 index) {
    T value;
    std::memcpy(&value, reinterpret_cast<const u8*>(table) + size_t(index) * sizeof(T), sizeof(T));
    return value;
}

void validate_cluster_dag(const PackedMeshView& view,
                          ValidationReport& report,
                          utl::vector<ErrorReport>& errors) {
    if (view.cluster_dag_version == 0) return;

    ++report.cluster_dag_mesh_count;
    report.cluster_dag_node_count    += view.cluster_dag_node_count;
    report.cluster_dag_group_count   += view.cluster_dag_group_count;
    report.cluster_dag_cluster_count += view.cluster_dag_cluster_count;
    report.cluster_dag_max_depth      = std::max(report.cluster_dag_max_depth, view.cluster_dag_max_depth);

    auto fail = [&](const char* code, const std::string& msg) {
        ++report.cluster_dag_errors;
        ++report.total_errors;
        errors.emplace_back(ErrorReport{Severity::Error, code,
            "validate: " + view.name + " CDAG: " + msg, "validate"});
    };

    if (view.cluster_dag_node_count == 0 || view.cluster_dag_group_count == 0 ||
        view.cluster_dag_cluster_count == 0) {
        fail("validate.cdag_empty", "empty nodes/groups/clusters");
        return;
    }
    if (view.cluster_dag_node_count > 0x00FFFFFFu || view.cluster_dag_group_count > 0x00FFFFFFu ||
        view.cluster_dag_cluster_count > 0x00FFFFFFu) {
        fail("validate.cdag_table_size", "node/group/cluster count exceeds 24-bit address range");
        return;
    }
    if (view.cluster_dag_geometry_digest == 0ull) {
        fail("validate.cdag_missing_digest", "geometry_digest is zero");
    }

    static_assert(kRuntimeMaxMeshletTriangles == cluster_dag::kTriBucketMaxTris[cluster_dag::kTriBucketCount - 1]);
    const bool paged = (view.cluster_dag_flags & cluster_dag::kDagBuildFlagGroupPages) != 0;
    u32 next_group = 0, group_end = 0;
    u64 next_vertex = 0, next_triangle = 0;

    // Check cluster ranges, vertex/triangle bounds, tri-buckets, and group monotonicity.
    u32 observed_buckets[cluster_dag::kTriBucketCount]{};
    for (u32 ci = 0; ci < view.cluster_dag_cluster_count; ++ci) {
        const auto c = read_dag_entry(view.cluster_dag_clusters, ci);
        if (c.vertex_count == 0 || c.vertex_count > kRuntimeMaxMeshletVertices ||
            c.triangle_count == 0 || c.triangle_count > kRuntimeMaxMeshletTriangles) {
            fail("validate.cdag_cluster_caps", "cluster " + std::to_string(ci) + " violates vertex/triangle caps");
            return;
        }
        const u32 expected_bucket = cluster_dag::ComputeTriBucket(c.triangle_count);
        const u32 stored_bucket   = cluster_dag::DecodeClusterTriBucket(c.flags);
        if (expected_bucket != stored_bucket) {
            fail("validate.cdag_bad_tri_bucket", "cluster " + std::to_string(ci) + " tri_bucket mismatch");
            return;
        }
        ++observed_buckets[stored_bucket];
        if ((c.flags & cluster_dag::kClusterFlagLeaf) != 0u) {
            ++report.cluster_dag_leaf_bucket_counts[stored_bucket];
            report.cluster_dag_leaf_actual_verts   += static_cast<u64>(c.triangle_count) * 3ull;
            report.cluster_dag_leaf_fixed384_verts += 384ull;
            report.cluster_dag_leaf_bucketed_verts += cluster_dag::kTriBucketMaxVerts[stored_bucket];
        }
        if (u64(c.vertex_offset) + c.vertex_count > view.cluster_dag_vertex_count ||
            u64(c.triangle_offset) + c.triangle_count * 3u > view.cluster_dag_triangle_bytes) {
            fail("validate.cdag_cluster_offsets", "cluster " + std::to_string(ci) + " offsets out of bounds");
            return;
        }
        if (c.group_id >= view.cluster_dag_group_count) {
            fail("validate.cdag_bad_group", "cluster " + std::to_string(ci) + " invalid group_id");
            return;
        }
        const auto group = read_dag_entry(view.cluster_dag_groups, c.group_id);
        if (paged) {
            // Each v1 page covers exactly one consecutive group, including
            // the 4-byte tail padding of the group's last triangle range.
            if (ci == group_end) {
                if (c.group_id != next_group || group.first_cluster != ci || !group.cluster_count ||
                    group.cluster_count > view.cluster_dag_cluster_count - ci) {
                    fail("validate.cdag_page_group", "invalid group range at cluster " + std::to_string(ci));
                    return;
                }
                group_end += group.cluster_count;
                ++next_group;
            }
            if (c.group_id + 1u != next_group || c.page_hint != next_group) {
                fail("validate.cdag_page_hint", "wrong page at cluster " + std::to_string(ci));
                return;
            }
            if (c.vertex_offset != next_vertex || c.triangle_offset != next_triangle) {
                fail("validate.cdag_page_offsets", "noncontiguous payload at cluster " + std::to_string(ci));
                return;
            }
            next_vertex += c.vertex_count;
            next_triangle += (3u * c.triangle_count + 3u) & ~3u;
            for (u32 v = 0; v < c.vertex_count; ++v) {
                if (read_dag_entry(view.cluster_dag_vertices, c.vertex_offset + v) >= view.num_vertices) {
                    fail("validate.cdag_page_vertex", "invalid position index at cluster " + std::to_string(ci));
                    return;
                }
            }
            for (u32 t = 0; t < 3u * c.triangle_count; ++t) {
                if (view.cluster_dag_triangles[c.triangle_offset + t] >= c.vertex_count) {
                    fail("validate.cdag_page_triangle", "invalid local index at cluster " + std::to_string(ci));
                    return;
                }
            }
        }
        if (c.refined_group_id != cluster_dag::kInvalidRef) {
            if (c.refined_group_id >= view.cluster_dag_group_count) {
                fail("validate.cdag_bad_refined", "cluster " + std::to_string(ci) + " invalid refined_group_id");
                return;
            }
            const auto child = read_dag_entry(view.cluster_dag_groups, c.refined_group_id);
            if (paged && child.depth >= group.depth) {
                fail("validate.cdag_page_depth", "invalid refinement depth at cluster " + std::to_string(ci));
                return;
            }
            if (group.simplified_error < child.simplified_error) {
                fail("validate.cdag_non_monotonic_error",
                     "cluster " + std::to_string(ci) + " group simplified_error < refined_group simplified_error");
                return;
            }
        }
    }

    if (paged && (next_group != view.cluster_dag_group_count ||
                  next_vertex != view.cluster_dag_vertex_count || next_triangle != view.cluster_dag_triangle_bytes)) {
        fail("validate.cdag_page_coverage", "group pages do not exactly cover the payload");
        return;
    }

    // Check header tri_bucket histogram matches observed cluster buckets.
    for (u32 b = 0; b < cluster_dag::kTriBucketCount; ++b) {
        if (observed_buckets[b] != view.cluster_dag_tri_buckets[b]) {
            fail("validate.cdag_bucket_histogram",
                 "header tri_bucket_counts[" + std::to_string(b) + "] mismatch");
            break;
        }
    }

    // Check 4-way BVH integrity: exact 1x coverage of all clusters + error monotonicity.
    std::vector<u32> cluster_cover(view.cluster_dag_cluster_count, 0u);
    for (u32 ni = 0; ni < view.cluster_dag_node_count; ++ni) {
        const auto node = read_dag_entry(view.cluster_dag_nodes, ni);
        for (u32 k = 0; k < cluster_dag::kHierarchyFanout; ++k) {
            const auto& ch = node.children[k];
            if (cluster_dag::IsEmptyChildRef(ch.child_ref)) continue;
            if (cluster_dag::IsLeafChildRef(ch.child_ref)) {
                const u32 first = cluster_dag::ChildRefIndex(ch.child_ref);
                const u32 cnt   = cluster_dag::LeafChildRefCount(ch.child_ref);
                if (cnt == 0 || first + cnt > view.cluster_dag_cluster_count) {
                    fail("validate.cdag_bvh_leaf_oob", "node " + std::to_string(ni) + " leaf range OOB");
                    return;
                }
                for (u32 ci = first; ci < first + cnt; ++ci) ++cluster_cover[ci];
            } else {
                const u32 child_node = cluster_dag::ChildRefIndex(ch.child_ref);
                if (child_node == 0 || child_node >= view.cluster_dag_node_count) {
                    fail("validate.cdag_bvh_child_oob", "node " + std::to_string(ni) + " internal child OOB");
                    return;
                }
                const auto cn = read_dag_entry(view.cluster_dag_nodes, child_node);
                for (u32 ck = 0; ck < cluster_dag::kHierarchyFanout; ++ck) {
                    if (cluster_dag::IsEmptyChildRef(cn.children[ck].child_ref)) continue;
                    if (ch.max_parent_lod_error < cn.children[ck].max_parent_lod_error) {
                        fail("validate.cdag_bvh_error_monotonic",
                             "node " + std::to_string(ni) + " max_parent_lod_error < child node error");
                        return;
                    }
                }
            }
        }
    }
    for (u32 ci = 0; ci < view.cluster_dag_cluster_count; ++ci) {
        if (cluster_cover[ci] != 1u) {
            fail("validate.cdag_bvh_coverage",
                 "cluster " + std::to_string(ci) + " covered " + std::to_string(cluster_cover[ci]) + " times by 4-way BVH");
            break;
        }
    }
}

}  // namespace

bool ValidateSceneBlob(const scene_data& data,
                       ValidationReport& report,
                       utl::vector<ErrorReport>& errors) {
    auto visitor = [&](u32 mesh_idx, const PackedMeshView& view) {
        ++report.mesh_count;
        report.meshlet_count += view.meshlet_count;

        // A9: lightmap UV sidecar stats (0 for legacy blobs).
        if (view.lightmap_uv_count > 0) {
            ++report.lightmap_uv_mesh_count;
            report.lightmap_uv_coord_count += view.lightmap_uv_count;
        }

        for (u32 i = 0; i < view.meshlet_count; ++i) {
            validate_meshlet(view.meshlets[i],
                             view.meshlet_vertex_count,
                             view.meshlet_triangle_count,
                             report, errors, view.name, i);
        }

        validate_cluster_dag(view, report, errors);
    };

    WalkSceneBlob(data, visitor, errors);
    // Any Error severity (parse failure or validation error) → fail.
    // Warnings (e.g. empty buffer) alone are acceptable.
    for (const auto& e : errors) {
        if (e.severity == Severity::Error) return false;
    }
    return true;
}

}  // namespace prism::tools::pipeline

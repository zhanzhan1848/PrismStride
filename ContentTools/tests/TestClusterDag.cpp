// Unit tests for ContentTools/modules/cluster_dag (Offline ClusterGroup DAG + 4-way BVH).
//
// Proves:
//   1. Cluster caps (128v/128t) & multi-level DAG convergence on high-poly/torus/seamed meshes
//   2. Watertight crack-free DAG cuts on closed manifolds across mixed-LOD thresholds
//   3. Strict monotonic error & conservative enclosing sphere containment
//   4. 4-way BVH exact 1x cluster coverage, AABB/sphere containment, error monotonicity
//   5. CPU simulation of UE 5.9 Adaptive Fanout (budget=6144 & budget=0) == linear DAG cut
//   6. Edge/degenerate cases (empty, single triangle, OOB indices)
//   7. SceneBlobWriter -> SceneBlobReader -> ValidateSceneBlob round-trip & backward compatibility

#include "common/ProcessableMesh.h"
#include "common/PipelineTypes.h"
#include "common/ErrorReport.h"
#include "modules/cluster_dag/ClusterDag.h"
#include "pipeline/AssetPipeline.h"
#include "pipeline/SceneBlobWriter.h"
#include "pipeline/SceneBlobReader.h"
#include "pipeline/Validator.h"
#include "meshoptimizer.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include "Graphics/RHI/Core/ClusterDagFile.h"
#include "Content/CookedMeshAdapter.h"
#include "Content/ContentToEngine.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace prism;
using namespace prism::tools;
using namespace prism::math;
using namespace prism::tools::cluster_dag;

namespace {

constexpr f32 kPi = 3.14159265358979323846f;

// Closed manifold UV sphere with normals and Texture UV seam along longitude 0.
ProcessableMesh make_uv_sphere(u32 stacks, u32 slices, f32 radius = 2.0f) {
    ProcessableMesh m;
    m.name = "uv_sphere";
    m.material_idx = 0;

    UVSet uv_set;
    uv_set.purpose = UVSetPurpose::Texture;

    auto push_v = [&](f32 x, f32 y, f32 z, f32 u, f32 v) {
        m.positions.push_back(v3{x * radius, y * radius, z * radius});
        m.normals.push_back(v3{x, y, z});
        uv_set.coords.push_back(v2{u, v});
    };

    // Grid with duplicated seam column (slices + 1) to exercise position-welded seam locking.
    for (u32 s = 0; s <= stacks; ++s) {
        const f32 v = static_cast<f32>(s) / static_cast<f32>(stacks);
        const f32 phi = v * kPi;
        const f32 y = (s == 0) ? 1.f : (s == stacks ? -1.f : std::cos(phi));
        const f32 r = (s == 0 || s == stacks) ? 0.f : std::sin(phi);
        for (u32 sl = 0; sl <= slices; ++sl) {
            const f32 u = static_cast<f32>(sl) / static_cast<f32>(slices);
            const f32 theta = (sl == slices ? 0.f : u * 2.f * kPi);
            push_v(r * std::cos(theta), y, r * std::sin(theta), u, v);
        }
    }
    m.uv_sets.push_back(std::move(uv_set));

    const u32 stride = slices + 1;
    for (u32 s = 0; s < stacks; ++s) {
        for (u32 sl = 0; sl < slices; ++sl) {
            const u32 a0 = s * stride + sl;
            const u32 a1 = a0 + 1;
            const u32 b0 = (s + 1) * stride + sl;
            const u32 b1 = b0 + 1;
            if (s > 0) {
                m.indices.push_back(a0);
                m.indices.push_back(b0);
                m.indices.push_back(a1);
            }
            if (s + 1 < stacks) {
                m.indices.push_back(a1);
                m.indices.push_back(b0);
                m.indices.push_back(b1);
            }
        }
    }
    return m;
}

// High-genus closed manifold torus.
ProcessableMesh make_torus(u32 major_segs, u32 minor_segs, f32 R = 3.0f, f32 r = 1.0f) {
    ProcessableMesh m;
    m.name = "torus";
    m.material_idx = 1;

    for (u32 i = 0; i < major_segs; ++i) {
        const f32 u = static_cast<f32>(i) / static_cast<f32>(major_segs) * 2.f * kPi;
        const f32 cu = std::cos(u), su = std::sin(u);
        for (u32 j = 0; j < minor_segs; ++j) {
            const f32 v = static_cast<f32>(j) / static_cast<f32>(minor_segs) * 2.f * kPi;
            const f32 cv = std::cos(v), sv = std::sin(v);
            const f32 x = (R + r * cv) * cu;
            const f32 y = r * sv;
            const f32 z = (R + r * cv) * su;
            m.positions.push_back(v3{x, y, z});
            m.normals.push_back(v3{cv * cu, sv, cv * su});
        }
    }
    for (u32 i = 0; i < major_segs; ++i) {
        const u32 ni = (i + 1) % major_segs;
        for (u32 j = 0; j < minor_segs; ++j) {
            const u32 nj = (j + 1) % minor_segs;
            const u32 a = i * minor_segs + j;
            const u32 b = ni * minor_segs + j;
            const u32 c = ni * minor_segs + nj;
            const u32 d = i * minor_segs + nj;
            m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
            m.indices.push_back(a); m.indices.push_back(c); m.indices.push_back(d);
        }
    }
    return m;
}

// Count unmatched undirected edges after welding vertices by position.
// On a closed manifold without cracks, every edge is shared by an even number of triangles (usually 2),
// so odd-count boundary edges == 0.
u32 count_cut_boundary_edges(const ProcessableMesh& mesh,
                             const ClusterDagData& dag,
                             const utl::vector<u32>& cut_clusters) {
    const u32 nv = static_cast<u32>(mesh.positions.size());
    std::vector<u32> pos_remap(nv);
    meshopt_generatePositionRemap(
        pos_remap.data(),
        reinterpret_cast<const f32*>(mesh.positions.data()),
        nv, sizeof(v3));

    std::map<std::pair<u32, u32>, u32> edge_counts;
    auto add_edge = [&](u32 a, u32 b) {
        if (a == b) return;
        if (a > b) std::swap(a, b);
        ++edge_counts[{a, b}];
    };

    for (u32 ci : cut_clusters) {
        const DagClusterWire& c = dag.clusters[ci];
        for (u32 t = 0; t < c.triangle_count; ++t) {
            const u8 l0 = dag.cluster_triangles[c.triangle_offset + t * 3 + 0];
            const u8 l1 = dag.cluster_triangles[c.triangle_offset + t * 3 + 1];
            const u8 l2 = dag.cluster_triangles[c.triangle_offset + t * 3 + 2];
            const u32 v0 = pos_remap[dag.cluster_vertices[c.vertex_offset + l0]];
            const u32 v1 = pos_remap[dag.cluster_vertices[c.vertex_offset + l1]];
            const u32 v2 = pos_remap[dag.cluster_vertices[c.vertex_offset + l2]];
            if (v0 == v1 || v1 == v2 || v0 == v2) continue;
            add_edge(v0, v1);
            add_edge(v1, v2);
            add_edge(v2, v0);
        }
    }

    u32 open_edges = 0;
    for (const auto& kv : edge_counts) {
        if ((kv.second & 1u) != 0u) ++open_edges;
    }
    return open_edges;
}

f32 dist3(const f32 a[3], const f32 b[3]) {
    const f32 dx = a[0] - b[0];
    const f32 dy = a[1] - b[1];
    const f32 dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}  // namespace

// 1. Caps & multi-level convergence
bool test_caps_and_convergence() {
    ProcessableMesh sphere = make_uv_sphere(64, 64); // ~8064 tris
    Params p; // default 128v/128t
    ClusterDagData dag;
    utl::vector<ErrorReport> errs;

    if (!Run(sphere, p, dag, errs)) return false;
    if (dag.empty() || dag.max_depth < 2u || dag.nodes.empty()) return false;

    u32 terminal_groups = 0;
    for (const auto& g : dag.groups) {
        if (g.simplified_error >= FLT_MAX * 0.5f) ++terminal_groups;
        if (g.cluster_count == 0 || g.first_cluster + g.cluster_count > dag.clusters.size()) return false;
    }
    if (terminal_groups == 0) return false;

    for (const auto& c : dag.clusters) {
        if (c.vertex_count == 0 || c.vertex_count > p.max_vertices) return false;
        if (c.triangle_count == 0 || c.triangle_count > p.max_triangles) return false;
        if ((c.triangle_offset & 3u) != 0u) return false;
        if (c.vertex_offset + c.vertex_count > dag.cluster_vertices.size()) return false;
        if (c.triangle_offset + c.triangle_count * 3u > dag.cluster_triangles.size()) return false;
        if (!std::isfinite(c.bounds_radius) || c.bounds_radius <= 0.f) return false;
        for (u32 t = 0; t < c.triangle_count * 3u; ++t) {
            if (dag.cluster_triangles[c.triangle_offset + t] >= c.vertex_count) return false;
        }
    }
    std::cout << "  [info] sphere64x64: depth=" << dag.max_depth
              << " groups=" << dag.groups.size()
              << " clusters=" << dag.clusters.size()
              << " bvh4_nodes=" << dag.nodes.size() << "\n";
    return true;
}

// 2. Watertight crack-free DAG cuts on closed manifolds (sphere + torus)
bool test_watertight_cuts() {
    const f32 proj_y = 1.0f / std::tan(60.f * kPi / 180.f * 0.5f);
    const f32 z_near = 0.05f;
    const f32 thresholds[] = {0.f, 0.0005f, 0.002f, 0.008f, 0.032f, 10.f};
    const f32 cams[][3] = {
        {0.f, 0.f, 6.f},
        {4.f, 3.f, 5.f},
        {-2.5f, 0.5f, 3.5f},
    };

    for (int shape = 0; shape < 2; ++shape) {
        ProcessableMesh mesh = (shape == 0) ? make_uv_sphere(48, 48) : make_torus(64, 32);
        Params p;
        ClusterDagData dag;
        utl::vector<ErrorReport> errs;
        if (!Run(mesh, p, dag, errs)) return false;

        u32 prev_tris = UINT32_MAX;
        for (f32 thr : thresholds) {
            for (const auto& cam : cams) {
                utl::vector<u32> cut;
                ExtractDagCutLinear(dag, cam, proj_y, z_near, thr, cut);
                if (cut.empty()) {
                    std::cerr << "  empty cut for shape=" << shape << " thr=" << thr << "\n";
                    return false;
                }
                const u32 open_edges = count_cut_boundary_edges(mesh, dag, cut);
                if (open_edges != 0u) {
                    std::cerr << "  CRACK detected! shape=" << shape
                              << " thr=" << thr << " open_edges=" << open_edges << "\n";
                    return false;
                }
            }
            // Verify coarse threshold produces strictly fewer triangles than finest cut at cam[0].
            utl::vector<u32> cut0;
            ExtractDagCutLinear(dag, cams[0], proj_y, z_near, thr, cut0);
            u32 tris = 0;
            for (u32 ci : cut0) tris += dag.clusters[ci].triangle_count;
            if (thr == 0.f) {
                prev_tris = tris;
            } else if (thr >= 10.f && tris >= prev_tris) {
                std::cerr << "  coarsest cut did not reduce triangles: " << tris << " vs " << prev_tris << "\n";
                return false;
            }
        }
    }
    return true;
}

// 3. Monotonicity & conservative sphere containment
bool test_monotonicity_and_containment() {
    ProcessableMesh torus = make_torus(64, 32);
    Params p;
    ClusterDagData dag;
    utl::vector<ErrorReport> errs;
    if (!Run(torus, p, dag, errs)) return false;

    for (u32 ci = 0; ci < dag.clusters.size(); ++ci) {
        const auto& c = dag.clusters[ci];
        if (c.refined_group_id == kInvalidRef) continue;
        const auto& self_g = dag.groups[c.group_id];
        const auto& ref_g  = dag.groups[c.refined_group_id];
        if (self_g.simplified_error < ref_g.simplified_error) return false;
        const f32 d = dist3(self_g.lod_center, ref_g.lod_center);
        if (d + ref_g.lod_radius > self_g.lod_radius + 1e-3f) return false;
    }

    // 4-way BVH exact 1x cluster coverage + internal sphere/AABB/error containment.
    std::vector<u32> cover(dag.clusters.size(), 0u);
    for (u32 ni = 0; ni < dag.nodes.size(); ++ni) {
        const auto& node = dag.nodes[ni];
        for (u32 k = 0; k < kHierarchyFanout; ++k) {
            const auto& ch = node.children[k];
            if (IsEmptyChildRef(ch.child_ref)) continue;
            if (IsLeafChildRef(ch.child_ref)) {
                const u32 first = ChildRefIndex(ch.child_ref);
                const u32 cnt = LeafChildRefCount(ch.child_ref);
                if (cnt == 0 || first + cnt > dag.clusters.size()) return false;
                for (u32 ci = first; ci < first + cnt; ++ci) ++cover[ci];
            } else {
                const u32 child_idx = ChildRefIndex(ch.child_ref);
                if (child_idx == 0 || child_idx >= dag.nodes.size()) return false;
                const auto& cn = dag.nodes[child_idx];
                for (u32 ck = 0; ck < kHierarchyFanout; ++ck) {
                    const auto& gch = cn.children[ck];
                    if (IsEmptyChildRef(gch.child_ref)) continue;
                    if (ch.max_parent_lod_error < gch.max_parent_lod_error) return false;
                    const f32 d = dist3(ch.lod_center, gch.lod_center);
                    if (d + gch.lod_radius > ch.lod_radius + 1e-3f) return false;
                    for (int a = 0; a < 3; ++a) {
                        if (ch.box_center[a] - ch.box_extent[a] > gch.box_center[a] - gch.box_extent[a] + 1e-3f) return false;
                        if (ch.box_center[a] + ch.box_extent[a] < gch.box_center[a] + gch.box_extent[a] - 1e-3f) return false;
                    }
                }
            }
        }
    }
    for (u32 c : cover) {
        if (c != 1u) return false;
    }
    return true;
}

// 4. UE 5.9 Adaptive Fanout 4-way BVH traversal == brute-force linear DAG cut
bool test_adaptive_fanout_equivalence() {
    ProcessableMesh sphere = make_uv_sphere(64, 64);
    Params p;
    p.max_leaf_clusters_per_slot = 8; // force deeper 4-way BVH to exercise multi-level adaptive steps
    ClusterDagData dag;
    utl::vector<ErrorReport> errs;
    if (!Run(sphere, p, dag, errs)) return false;

    const f32 proj_y = 1.0f / std::tan(60.f * kPi / 180.f * 0.5f);
    const f32 z_near = 0.05f;
    const f32 thresholds[] = {0.f, 0.0005f, 0.002f, 0.01f, 0.05f, 10.f};
    const f32 cams[][3] = {
        {0.f, 0.f, 5.f},
        {3.f, 4.f, 5.f},
        {-6.f, -2.f, 1.f},
        {0.f, 15.f, 0.f},
        {0.5f, 0.5f, 2.2f},
    };

    u32 total_dispatches_adaptive = 0;
    u32 total_dispatches_native   = 0;

    for (f32 thr : thresholds) {
        for (const auto& cam : cams) {
            utl::vector<u32> linear_cut, adaptive_cut, native_cut;
            u32 disp_a = 0, disp_n = 0, visited_a = 0;
            ExtractDagCutLinear(dag, cam, proj_y, z_near, thr, linear_cut);
            Traverse4WayBvhAdaptive(dag, cam, proj_y, z_near, thr, /*thread_budget=*/6144u, adaptive_cut, &disp_a, &visited_a);
            Traverse4WayBvhAdaptive(dag, cam, proj_y, z_near, thr, /*thread_budget=*/0u, native_cut, &disp_n, nullptr);

            std::sort(linear_cut.begin(), linear_cut.end());
            std::sort(adaptive_cut.begin(), adaptive_cut.end());
            std::sort(native_cut.begin(), native_cut.end());

            if (linear_cut.size() != adaptive_cut.size() ||
                !std::equal(linear_cut.begin(), linear_cut.end(), adaptive_cut.begin())) {
                std::cerr << "  adaptive BVH mismatch vs linear cut! thr=" << thr
                          << " linear=" << linear_cut.size() << " adaptive=" << adaptive_cut.size() << "\n";
                return false;
            }
            if (linear_cut.size() != native_cut.size() ||
                !std::equal(linear_cut.begin(), linear_cut.end(), native_cut.begin())) {
                return false;
            }
            total_dispatches_adaptive += disp_a;
            total_dispatches_native   += disp_n;
        }
    }
    std::cout << "  [info] adaptive dispatches=" << total_dispatches_adaptive
              << " vs native(1-level/dispatch)=" << total_dispatches_native << "\n";
    return total_dispatches_adaptive <= total_dispatches_native;
}

// 5. Edge / degenerate inputs
bool test_edge_cases() {
    Params p;
    ClusterDagData dag;
    utl::vector<ErrorReport> errs;

    // Empty mesh
    ProcessableMesh empty;
    if (Run(empty, p, dag, errs)) return false;
    if (!dag.empty()) return false;

    // Single triangle
    ProcessableMesh tri;
    tri.name = "single_tri";
    tri.positions.push_back(v3{0.f, 0.f, 0.f});
    tri.positions.push_back(v3{1.f, 0.f, 0.f});
    tri.positions.push_back(v3{0.f, 1.f, 0.f});
    tri.indices.push_back(0); tri.indices.push_back(1); tri.indices.push_back(2);
    errs.clear();
    if (!Run(tri, p, dag, errs)) return false;
    if (dag.clusters.size() != 1u || dag.groups.size() != 1u || dag.nodes.size() != 1u) return false;

    // The fixed draw and the largest draw bucket both stop at 128 triangles.
    Params oversized = p;
    oversized.max_triangles = pipeline::kRuntimeMaxMeshletTriangles + 1u;
    errs.clear();
    if (Run(tri, oversized, dag, errs) || !dag.empty() || errs.empty() ||
        errs[0].code != "cluster_dag.invalid_params") return false;

    // OOB triangle filtered cleanly
    tri.indices.push_back(0); tri.indices.push_back(999); tri.indices.push_back(2);
    errs.clear();
    if (!Run(tri, p, dag, errs)) return false;
    if (dag.clusters.size() != 1u || dag.clusters[0].triangle_count != 1u) return false;
    return true;
}

// Exercise real file offsets (the CDAG starts after the model header and mesh)
// and retain the reader beyond the lifetime of the parsing buffer.
static bool test_group_pages(const std::vector<u8>& scene, const pipeline::PackedMeshView& view) {
    namespace rhi = prism::graphics::rhi;
    static_assert(kDagBuildFlagGroupPages == rhi::kDagBuildFlagGroupPages);
    if (!(view.cluster_dag_flags & kDagBuildFlagGroupPages) || view.cluster_dag_group_count < 2u)
        return false;
    constexpr size_t cdagHeader = 12 + 80;
    const size_t start = reinterpret_cast<const u8*>(view.cluster_dag_nodes) - scene.data() - cdagHeader;
    const size_t groups = reinterpret_cast<const u8*>(view.cluster_dag_groups) - scene.data();
    const size_t clusters = reinterpret_cast<const u8*>(view.cluster_dag_clusters) - scene.data();
    const size_t vertices = reinterpret_cast<const u8*>(view.cluster_dag_vertices) - scene.data();
    const size_t triangles = view.cluster_dag_triangles - scene.data();
    const size_t end = triangles + view.cluster_dag_triangle_bytes;
    auto open = [](const std::vector<u8>& bytes, size_t available) -> std::shared_ptr<const rhi::DagPageFile> {
        auto* f = std::tmpfile();
        if (!f) return {};
        auto file = std::make_shared<rhi::DagPageFile>(f, bytes.size());
        if (std::fwrite(bytes.data(), 1, available, f) != available || std::fflush(f)) return {};
        return file;
    };
    auto parse = [&](const std::vector<u8>& bytes, const std::shared_ptr<const rhi::DagPageFile>& file,
                     rhi::RHIClusterDagData& dag) {
        const u8* cursor = bytes.data() + start;
        return rhi::ParseClusterDagSection(cursor, bytes.data() + end, &dag, file, start, view.num_vertices)
            && cursor == bytes.data() + end;
    };
    auto validate = [](std::vector<u8>& bytes, const char* expected = nullptr) {
        scene_data sd{};
        sd.buffer = bytes.data();
        sd.buffer_size = static_cast<u32>(bytes.size());
        pipeline::ValidationReport report{};
        utl::vector<ErrorReport> errors;
        const bool ok = pipeline::ValidateSceneBlob(sd, report, errors);
        if (!expected) return ok;
        return !ok && report.cluster_dag_errors &&
               std::any_of(errors.begin(), errors.end(), [expected](const ErrorReport& e) {
                   return e.code == expected;
               });
    };
    rhi::RHIClusterDagData eager, paged;
    if (!parse(scene, {}, eager) || eager.page_source || eager.cluster_vertices.empty()) return false;
    {
        auto scratch = scene;
        if (!parse(scratch, open(scratch, scratch.size()), paged) || !paged.page_source ||
            !paged.cluster_vertices.empty() || !paged.cluster_triangles.empty()) return false;
    }
    if (paged.page_source->VertexCount() != eager.cluster_vertices.size() ||
        paged.page_source->TriangleBytes() != eager.cluster_triangles.size()) return false;
    std::vector<u32> v;
    std::vector<u8> t;
    for (u32 i = view.cluster_dag_group_count; i-- > 0;) {
        const auto& g = paged.groups[i];
        const auto& first = paged.clusters[g.first_cluster];
        const auto& last = paged.clusters[g.first_cluster + g.cluster_count - 1u];
        if (!paged.page_source->ReadGroup(i, v, t) ||
            v.size() != last.vertex_offset + last.vertex_count - first.vertex_offset ||
            t.size() != last.triangle_offset + ((last.triangle_count * 3u + 3u) & ~3u) - first.triangle_offset ||
            !std::equal(v.begin(), v.end(), eager.cluster_vertices.data() + first.vertex_offset) ||
            !std::equal(t.begin(), t.end(), eager.cluster_triangles.data() + first.triangle_offset)) return false;
    }
    // Combine only selected groups. Compare every subset of the first
    // eight groups with the union of its individual cluster byte ranges.
    const u32 testGroups = std::min<u32>(8, view.cluster_dag_group_count);
    if constexpr (!rhi::DagPageFile::HasReadAdvice) {
        bool scanned = false;
        paged.page_source->AdviseGroups([&](auto) { scanned = true; return true; });
        if (scanned) return false;
    }
    for (u32 page : {4096u, 16384u}) {
        for (u32 mask = 0; mask < (1u << testGroups); ++mask) {
            std::vector<u8> wanted((end + page - 1) / page), actual(wanted.size());
            auto mark = [&](auto& bits, size_t at, size_t bytes) {
                for (size_t j = at / page; j <= (at + bytes - 1) / page; ++j) bits[j] = 1;
            };
            for (const auto& c : paged.clusters) {
                if (c.group_id >= testGroups || !(mask & (1u << c.group_id))) continue;
                mark(wanted, vertices + size_t(c.vertex_offset) * sizeof(u32), c.vertex_count * sizeof(u32));
                mark(wanted, triangles + c.triangle_offset, (3 * c.triangle_count + 3u) & ~3u);
            }
            bool valid = true;
            paged.page_source->VisitAdviceRanges(page, [&](auto emit) {
                for (u32 i = 0; i < testGroups;) {
                    if (!(mask & (1u << i))) { ++i; continue; }
                    const u32 first = i;
                    do { ++i; } while (i < testGroups && (mask & (1u << i)));
                    if (!emit(first, i - first)) return false;
                }
                return true;
            }, [&](u64 start, u64 size) {
                if (!size || start >= end || size > end - start) valid = false;
                else mark(actual, start, size);
            });
            if (!valid || wanted != actual) return false;
        }
    }
    // Exercise the runtime reader with a C++17 payload, independent of
    // the engine's span implementation. Failed batches publish no outputs.
    struct Payload {
        std::vector<u32> indices;
        std::vector<u8> triangles;
        void Allocate(size_t nv, size_t nt) { indices.resize(nv); triangles.resize(nt); }
    };
    Payload firstPage, nextPage;
    Payload* pages[] = {&firstPage, &nextPage};
    constexpr u32 run = rhi::DagPageFile::MaxReadBlocks > 1 ? 2 : 1;
    if (view.cluster_dag_group_count < run ||
        !paged.page_source->ReadAdjacent(0, run, pages) ||
        firstPage.indices != v || firstPage.triangles != t ||
        paged.page_source->ReadAdjacent(view.cluster_dag_group_count - run + 1, run, pages) ||
        paged.page_source->ReadAdjacent(0, 0, pages) ||
        paged.page_source->ReadAdjacent(0, rhi::DagPageFile::MaxReadBlocks + 1, pages)) return false;
    if (run > 1) {
        std::vector<u32> refs;
        std::vector<u8> tris;
        if (!paged.page_source->ReadGroup(1, refs, tris) ||
            nextPage.indices != refs || nextPage.triangles != tris) return false;
        auto bytes = scene;
        const auto& second = paged.clusters[paged.groups[1].first_cluster];
        std::memcpy(bytes.data() + vertices + sizeof(u32) * second.vertex_offset,
                    &view.num_vertices, sizeof(u32));
        firstPage.indices[0] = UINT32_MAX;
        if (!parse(bytes, open(bytes, bytes.size()), paged) || !paged.page_source ||
            paged.page_source->ReadAdjacent(0, run, pages) || firstPage.indices[0] != UINT32_MAX ||
            nextPage.indices != refs || nextPage.triangles != tris) return false;
    }
    const auto originalV = v;
    const auto originalT = t;
    if (paged.page_source->ReadGroup(view.cluster_dag_group_count, v, t)) return false;

    // Damaged payloads and short reads fail on demand without exposing partial data.
    for (int fault = 0; fault < 3; ++fault) {
        auto bytes = scene;
        if (fault == 0) std::memcpy(bytes.data() + vertices, &view.num_vertices, sizeof(u32));
        if (fault == 1) bytes[triangles] = 255u;
        if (fault == 0 && !validate(bytes, "validate.cdag_page_vertex")) return false;
        if (fault == 1 && !validate(bytes, "validate.cdag_page_triangle")) return false;
        auto file = open(bytes, fault == 2 ? vertices : bytes.size());
        if (!file || !parse(bytes, file, paged) || !paged.page_source ||
            paged.page_source->ReadGroup(0, v, t) || v != originalV || t != originalT) return false;
    }

    // A paged v1 must not silently accept a missing hint or a range from
    // another page. Without the extension bit, old v1 payloads load eagerly.
    auto old = scene;
    const u32 zero = 0;
    for (u32 i = 0; i < view.cluster_dag_cluster_count; ++i) {
        std::memcpy(old.data() + clusters + sizeof(DagClusterWire) * i + offsetof(DagClusterWire, page_hint),
                    &zero, sizeof(zero));
    }
    const u8* cursor = old.data() + start;
    if (rhi::ParseClusterDagSection(cursor, old.data() + end, &paged) || cursor != old.data() + start ||
        !validate(old, "validate.cdag_page_hint")) return false;
    auto reject = [&](size_t field, u32 bad, const char* error) {
        auto bytes = scene;
        std::memcpy(bytes.data() + field, &bad, sizeof(bad));
        return validate(bytes, error) && !parse(bytes, {}, paged);
    };
    if (!reject(groups + offsetof(ClusterGroupWire, cluster_count), UINT32_MAX, "validate.cdag_page_group") ||
        !reject(groups + sizeof(ClusterGroupWire) + offsetof(ClusterGroupWire, first_cluster), 0,
                "validate.cdag_page_group") ||
        !reject(clusters + sizeof(DagClusterWire) + offsetof(DagClusterWire, vertex_offset), 0,
                "validate.cdag_page_offsets") ||
        !reject(clusters + sizeof(DagClusterWire) + offsetof(DagClusterWire, triangle_offset), 0,
                "validate.cdag_page_offsets") ||
        !reject(clusters + offsetof(DagClusterWire, refined_group_id), 0, "validate.cdag_page_depth") ||
        !reject(clusters + offsetof(DagClusterWire, triangle_count), 129, "validate.cdag_cluster_caps") ||
        !reject(clusters + offsetof(DagClusterWire, vertex_offset), UINT32_MAX, "validate.cdag_cluster_offsets"))
        return false;
    const u32 legacyFlags = view.cluster_dag_flags & ~kDagBuildFlagGroupPages;
    std::memcpy(old.data() + start + 12, &legacyFlags, sizeof(legacyFlags));
    auto legacy = open(old, old.size());
    if (!legacy || !validate(old) || !parse(old, legacy, paged) || paged.page_source ||
        paged.cluster_vertices.size() != eager.cluster_vertices.size() ||
        paged.cluster_triangles.size() != eager.cluster_triangles.size()) return false;
    std::cout << "  [info] group pages=" << view.cluster_dag_group_count
              << " exact reads, fault rejection, eager v1 fallback\n";
    return true;
}

// 6. SceneBlobWriter -> SceneBlobReader -> ValidateSceneBlob round-trip & backward compatibility
bool test_blob_roundtrip_and_compat() {
    auto run_scene = [](bool enable_dag, std::vector<u8>& out_buf,
                        pipeline::ValidationReport& report) -> bool {
        ProcessableScene sc;
        sc.name = "dag_test_scene";
        ProcessableLod lod0;
        lod0.screen_threshold = 0.5f;
        lod0.meshes.push_back(make_uv_sphere(32, 32));
        lod0.meshes[0].tangents.resize(lod0.meshes[0].positions.size(), v4{1,0,0,1});
        sc.lods.push_back(std::move(lod0));

        pipeline::Config cfg;
        cfg.enable_remesh      = false;
        cfg.enable_lod         = true;
        cfg.enable_meshlet     = true;
        cfg.enable_cluster_dag = enable_dag;

        pipeline::Result res;
        pipeline::Run(std::move(sc), cfg, res);
        if (res.packed.empty()) return false;

        const size_t sz = pipeline::GetSceneSize(res.scene.name, res.scene.materials, res.packed);
        out_buf.resize(sz);
        utl::blob_stream_writer w{out_buf.data(), out_buf.size()};
        pipeline::SerializeScene(res.scene.name, res.scene.materials, res.packed, w);
        if (w.position() != out_buf.data() + out_buf.size()) return false;

        scene_data sd{};
        sd.buffer = out_buf.data();
        sd.buffer_size = static_cast<u32>(out_buf.size());

        utl::vector<ErrorReport> errs;
        if (!pipeline::ValidateSceneBlob(sd, report, errs)) {
            for (const auto& e : errs) {
                std::cerr << "  validate err: " << e.code << ": " << e.message << "\n";
            }
            return false;
        }
        return true;
    };

    std::vector<u8> buf_off, buf_on;
    pipeline::ValidationReport rep_off, rep_on;
    if (!run_scene(false, buf_off, rep_off)) return false;
    if (!run_scene(true,  buf_on,  rep_on))  return false;

    if (rep_off.cluster_dag_mesh_count != 0u) return false;
    if (rep_on.cluster_dag_mesh_count != 1u) return false; // LOD 0 only, not lower discrete LODs
    if (rep_on.cluster_dag_errors != 0u) return false;
    if (rep_on.cluster_dag_node_count == 0u || rep_on.cluster_dag_cluster_count == 0u) return false;
    if (buf_on.size() <= buf_off.size()) return false;

    // Verify SceneBlobReader zero-copy view recovers canonical elements_type with 0x180 stripped.
    scene_data sd{};
    sd.buffer = buf_on.data();
    sd.buffer_size = static_cast<u32>(buf_on.size());
    utl::vector<ErrorReport> read_errs;
    u32 dag_meshes_seen = 0;
    bool pages_ok = false;
    pipeline::WalkSceneBlob(sd, [&](u32, const pipeline::PackedMeshView& view) {
        if ((static_cast<u32>(view.elements_type) & elements::elements_type::cluster_dag_flag) != 0u) {
            dag_meshes_seen = 9999u; // flag leaked!
        }
        if (view.cluster_dag_version == kClusterDagVersion) {
            ++dag_meshes_seen;
            pages_ok = view.has_tangent_frame && test_group_pages(buf_on, view);
        }
    }, read_errs);
    if (!read_errs.empty() || dag_meshes_seen != 1u || !pages_ok) return false;
    static_assert(elements::elements_type::cluster_dag_flag == 0x100u);
    static_assert(elements::elements_type::tangent_frame_flag == 0x80u);
    auto load = [&](const std::vector<u8>& bytes, bool expected) {
        std::vector<u8> blob;
        if (!content::normalize_cooked_mesh_scene(bytes.data(), bytes.size(), blob)) return false;
        const auto geom = content::create_resource(blob.data(), content::asset_type::mesh);
        if (!id::is_valid(geom)) return false;
        id::id_type sub = id::invalid_id;
        content::get_submesh_gpu_ids(geom, 1, &sub);
        graphics::rhi::RHIMeshAsset asset{};
        const bool ok = id::is_valid(sub) && content::get_rhi_mesh_asset(sub, asset) &&
            asset.has_tangent_frame == (bytes.size() != buf_off.size()) && asset.elements_type == elements::elements_type::static_normal_texture &&
            asset.cluster_dag.HasDag() == expected && !asset.meshlets.empty();
        content::destroy_resource(geom, content::asset_type::mesh);
        return ok;
    };
    if (!load(buf_off, false) || !load(buf_on, true)) return false;
    const char magic[] = "CDAG";
    auto it = std::search(buf_on.begin(), buf_on.end(), magic, magic + 4);
    if (it == buf_on.end()) return false;
    *it = 'X';
    if (!load(buf_on, false)) return false;
    *it = 'C';
    it[4] ^= 1;
    if (!load(buf_on, false)) return false;
    return true;
}

// 7. Bistro-driven metadata (digest, AABB, tri-buckets) + CSM ortho shadow cascade cuts
bool test_ortho_shadow_and_bistro_metadata() {
    ProcessableMesh sphere = make_uv_sphere(64, 64, 4.0f); // radius 4m
    Params p;
    ClusterDagData dag, dag2;
    utl::vector<ErrorReport> errs;
    if (!Run(sphere, p, dag, errs) || !Run(sphere, p, dag2, errs)) return false;

    // Authoritative digest & local AABB
    if (dag.geometry_digest == 0ull || dag.geometry_digest != dag2.geometry_digest) return false;
    for (int k = 0; k < 3; ++k) {
        if (std::fabs(dag.mesh_aabb_min[k] + 4.0f) > 1e-3f) return false;
        if (std::fabs(dag.mesh_aabb_max[k] - 4.0f) > 1e-3f) return false;
    }

    // Tri-bucket sum == total clusters
    u32 bucket_sum = 0;
    for (u32 b = 0; b < kTriBucketCount; ++b) bucket_sum += dag.tri_bucket_counts[b];
    if (bucket_sum != dag.clusters.size()) return false;

    // 4 simulated CSM cascades (near -> far): texel size grows from 2mm to 30cm
    const f32 texel_sizes[4] = {0.002f, 0.015f, 0.06f, 0.30f};
    u32 cascade_tris[4]{};
    for (int c = 0; c < 4; ++c) {
        utl::vector<u32> cut;
        Traverse4WayBvhOrtho(dag, texel_sizes[c], /*texel_error_threshold=*/1.0f,
                             /*thread_budget=*/6144u, cut);
        if (cut.empty()) return false;
        if (count_cut_boundary_edges(sphere, dag, cut) != 0u) return false;
        for (u32 ci : cut) cascade_tris[c] += dag.clusters[ci].triangle_count;
    }
    std::cout << "  [info] CSM ortho cascade tris (c0..c3): "
              << cascade_tris[0] << " -> " << cascade_tris[1] << " -> "
              << cascade_tris[2] << " -> " << cascade_tris[3] << "\n";
    // Farther cascades must select monotonically <= triangles and strictly fewer by cascade 3.
    if (cascade_tris[1] > cascade_tris[0] || cascade_tris[2] > cascade_tris[1] ||
        cascade_tris[3] > cascade_tris[2] || cascade_tris[3] >= cascade_tris[0]) {
        return false;
    }
    return true;
}

// Only the final touched byte determines the last VM page. In particular
// an exclusive end on a page boundary must not bridge the following gap.
static bool test_advice_boundaries() {
    using File = prism::graphics::rhi::DagPageFile;
    using Span = std::pair<u64, u64>;
    for (u64 page : {4096ull, 16384ull}) {
        auto run = [&](u64 firstEnd, u64 secondBegin) {
            std::vector<Span> hints;
            File::VisitAdviceRanges(page, [&](u32 stream, auto emit) {
                return stream ? emit(secondBegin, 1) : emit(13, firstEnd - 13);
            }, [&](u64 start, u64 length) { hints.emplace_back(start, length); });
            return hints;
        };
        if (run(page, 2 * page) != std::vector<Span>{{13, page - 13}, {2 * page, 1}} ||
            run(page, 2 * page - 1) != std::vector<Span>{{13, 2 * page - 13}} ||
            run(page + 1, 2 * page) != std::vector<Span>{{13, 2 * page - 12}}) return false;
    }
    // A platform without page hints must neither scan nor issue ranges.
    bool touched = false;
    File::VisitAdviceRanges(0, [&](u32, auto) { touched = true; return true; },
                              [&](u64, u64) { touched = true; });
    if (touched || (!File::HasReadAdvice && File::AdvicePageBytes() != 0)) return false;
    File::VisitAdviceRanges(4096, [](u32 stream, auto emit) {
        return stream ? false : emit(13, 3); // cancelled before the second array
    }, [&](u64, u64) { touched = true; });
    File::VisitAdviceRanges(4096, [](u32, auto emit) {
        return emit(UINT64_MAX - 3, 8);
    }, [&](u64, u64) { touched = true; });
    return !touched;
}

// For all masks of nine attribute pages, compare the hinted VM pages
// against the independent union of the original position and element reads.
static bool test_attribute_advice() {
    namespace rhi = prism::graphics::rhi;
    constexpr u32 width = 256, count = 8 * width + 9;
    constexpr u64 p0 = 13;
    for (u32 page : {4096u, 16384u}) {
        for (u32 stride : {20u, 24u}) {
            for (u64 gap : {3ull, 32768ull}) {
                const u64 e0 = p0 + count * 12 + gap, size = e0 + count * stride;
                auto file = std::make_shared<rhi::DagPageFile>(nullptr, size);
                auto source = rhi::DagVertexPages::Create(file, p0, e0, count, stride);
                if (!source) return false;
                for (u32 mask = 0; mask < 512; ++mask) {
                    std::vector<u8> expected((size + page - 1) / page), actual(expected.size());
                    auto visit = [&](auto emit) {
                        for (u32 i = 0; i < 9; ++i) {
                            if (!(mask & (1u << i))) continue;
                            const u32 first = i * width, n = std::min(width, count - first);
                            if (!emit(first, n)) return false;
                        }
                        return true;
                    };
                    auto mark = [&](auto& pages, u64 start, u64 bytes) {
                        for (u64 i = start / page; i <= (start + bytes - 1) / page; ++i) pages[i] = 1;
                    };
                    visit([&](u32 first, u32 n) {
                        mark(expected, p0 + first * 12, n * 12);
                        mark(expected, e0 + first * stride, n * stride);
                        return true;
                    });
                    u64 end = 0;
                    bool valid = true;
                    source->VisitAdviceRanges(page, visit, [&](u64 at, u64 bytes) {
                        if (!bytes || at >= size || bytes > size - at ||
                            (end && at / page <= (end - 1) / page + 1)) {
                            valid = false;
                            return;
                        }
                        mark(actual, at, bytes);
                        end = at + bytes;
                    });
                    if (!valid || actual != expected) return false;
                }
            }
        }
    }
    return true;
}

// Mesh prefix offsets can be unaligned. The page source outlives the parser
// view and must not publish either array when one of the reads fails.
bool test_vertex_pages() {
    namespace rhi = prism::graphics::rhi;
    constexpr u32 count = 2057;
    constexpr size_t p0 = 13;
    constexpr size_t e0 = p0 + count * 12 + 3;
    for (u32 stride : {20u, 24u}) {
        const size_t length = e0 + count * stride;
        std::vector<u8> bytes(length);
        for (size_t i = 0; i < length; ++i) bytes[i] = u8(37 * i + i / 257);
        const auto open = [&](size_t available) -> std::shared_ptr<const rhi::DagPageFile> {
            auto* f = std::tmpfile();
            if (!f) return {};
            auto file = std::make_shared<rhi::DagPageFile>(f, length);
            if (std::fwrite(bytes.data(), 1, available, f) != available || std::fflush(f)) return {};
            return file;
        };
        auto file = open(length);
        auto pages = rhi::DagVertexPages::Create(file, p0, e0, count, stride);
        if (!pages || pages->VertexCount() != count || pages->ElementStride() != stride ||
            rhi::DagVertexPages::Create(file, p0, e0 - 4, count, stride) ||
            rhi::DagVertexPages::Create(file, p0, e0 + 1, count, stride) ||
            rhi::DagVertexPages::Create(file, p0, e0, count, 8) ||
            rhi::DagVertexPages::Create(file, UINT64_MAX, e0, count, stride)) return false;
        file.reset();
        std::vector<u8> p(1024 * 12), e(1024 * stride);
        for (u32 start : {2048u, 0u, 1024u, 1021u}) {
            const u32 n = std::min(1024u, count - start);
            if (!pages->ReadRange(start, n, p.data(), e.data()) ||
                std::memcmp(p.data(), bytes.data() + p0 + 12 * start, n * 12) ||
                std::memcmp(e.data(), bytes.data() + e0 + stride * start, n * stride)) return false;
        }
        if (pages->ReadRange(count, 1, p.data(), e.data()) ||
            pages->ReadRange(1, UINT32_MAX, p.data(), e.data()) ||
            pages->ReadRange(0, 1, nullptr, e.data())) return false;

    }
    return true;
}

static bool test_page_index_bounds() {
    namespace rhi = prism::graphics::rhi;
    rhi::RHIClusterDagData dag;
    dag.nodes.resize(1);
    dag.groups.resize(1);
    dag.groups[0].first_cluster = 0;
    dag.groups[0].cluster_count = 3;
    dag.clusters.resize(3);
    std::vector<u32> refs;
    std::vector<u8> triangles;
    auto append = [&](u32 i, u32 vertices, u32 tris) {
        auto& c = dag.clusters[i];
        c.group_id = 0;
        c.page_hint = 1;
        c.refined_group_id = UINT32_MAX;
        c.vertex_offset = static_cast<u32>(refs.size());
        c.triangle_offset = static_cast<u32>(triangles.size());
        c.vertex_count = vertices;
        c.triangle_count = tris;
        refs.insert(refs.end(), vertices, 0x80000000u);
        triangles.insert(triangles.end(), 3 * tris, static_cast<u8>(vertices - 1));
        while (triangles.size() % 4) triangles.push_back(255); // poison padding
    };
    append(0, 5, 1);
    append(1, 202, 23); // starts at byte 4, spans several vectors plus a tail
    append(2, 256, 128);
    std::vector<u32> v;
    std::vector<u8> t;
    auto read = [&](bool valid) {
        auto* f = std::tmpfile();
        if (!f) return false;
        auto file = std::make_shared<rhi::DagPageFile>(f, refs.size() * sizeof(u32) + triangles.size());
        return std::fwrite(refs.data(), sizeof(u32), refs.size(), f) == refs.size() &&
               std::fwrite(triangles.data(), 1, triangles.size(), f) == triangles.size() &&
               !std::fflush(f) && rhi::DagPageSource::Initialize(dag, file, 0,
                   static_cast<u32>(refs.size()), static_cast<u32>(triangles.size()), 0x80000001u) &&
               dag.page_source->ReadGroup(0, v, t) == valid;
    };
    if (!read(true) || v != refs || t != triangles) return false;
    for (size_t pos : {size_t(15), size_t(16), refs.size() - 1}) {
        ++refs[pos];
        if (!read(false)) return false;
        --refs[pos];
        if (v != refs || t != triangles) return false;
    }
    for (size_t pos : {4u, 35u, 36u, 67u, 68u, 72u}) {
        ++triangles[pos];
        if (!read(false)) return false;
        --triangles[pos];
        if (v != refs || t != triangles) return false;
    }
    return true;
}

bool test_open_material_cuts() {
    // Two adjacent panels with separate seam vertices, like a glTF import.
    ProcessableMesh mesh;
    std::vector<u32> keys;
    constexpr u32 n = 32;
    for (u32 panel = 0; panel < 2; ++panel) {
        const u32 base = static_cast<u32>(mesh.positions.size());
        for (u32 y = 0; y <= n; ++y)
            for (u32 x = 0; x <= n; ++x)
                mesh.positions.emplace_back(v3{float(panel*n+x), float(y), 0.f});
        for (u32 y = 0; y < n; ++y) {
            for (u32 x = 0; x < n; ++x) {
                const u32 v = base + y*(n+1)+x;
                for (u32 index : {v, v+1, v+n+1, v+n+1, v+1, v+n+2}) mesh.indices.push_back(index);
                keys.insert(keys.end(), 2, panel);
            }
        }
    }
    ClusterDagData dag;
    utl::vector<ErrorReport> errors;
    if (!Run(mesh, Params{}, dag, errors, keys) || dag.max_depth < 2) return false;
    const f32 camera[3] = {0.f, 0.f, 12.f};
    for (float error : {0.f, .1f, 1000.f}) {
        utl::vector<u32> cut;
        ExtractDagCutLinear(dag, camera, 1.f, .1f, error, cut);
        if (count_cut_boundary_edges(mesh, dag, cut) != 6*n) return false;
        float twice_area[2]{};
        for (u32 i : cut) {
            const auto& c = dag.clusters[i];
            if (c.material_slot > 1) return false;
            const auto point = [&](u32 t) {
                return mesh.positions[dag.cluster_vertices[c.vertex_offset+dag.cluster_triangles[c.triangle_offset+t]]];
            };
            for (u32 t=0; t<3*c.triangle_count; t+=3) {
                const auto a = point(t), b = point(t+1), d = point(t+2);
                twice_area[c.material_slot] += (b.x-a.x)*(d.y-a.y) - (d.x-a.x)*(b.y-a.y);
            }
        }
        if (twice_area[0] != 2*n*n || twice_area[1] != 2*n*n) return false;
    }
    return true;
}

bool test_material_cuts() {
    auto mesh = make_torus(64, 32);
    std::vector<u32> keys(mesh.indices.size()/3);
    for (size_t i=0; i<keys.size(); ++i) keys[i] = i < keys.size()/2 ? 17u : 0xfedcba12u;
    Params params;
    params.partition_size = 4;
    ClusterDagData dag;
    utl::vector<ErrorReport> errors;
    if (!Run(mesh, params, dag, errors, keys) || dag.max_depth < 2) return false;
    u32 leaves = 0;
    for (const auto& c : dag.clusters) {
        if (c.material_slot != 17u && c.material_slot != 0xfedcba12u) return false;
        if (c.refined_group_id != kInvalidRef) {
            const auto& g = dag.groups[c.refined_group_id];
            for (u32 i=0; i<g.cluster_count; ++i)
                if (dag.clusters[g.first_cluster+i].material_slot != c.material_slot) return false;
        } else {
            leaves += c.triangle_count;
            for (u32 i=0; i<c.vertex_count; ++i) {
                const auto ring = dag.cluster_vertices[c.vertex_offset+i]/32;
                if (c.material_slot == 17u ? ring>32 : (ring!=0 && ring<32)) return false;
            }
        }
    }
    if (leaves != keys.size()) return false;
    const f32 camera[3] = {0.f, 0.f, 12.f};
    for (float error : {0.f, .001f, .01f, .1f, 100.f}) {
        utl::vector<u32> cut;
        ExtractDagCutLinear(dag, camera, 1.f, .1f, error, cut);
        unsigned seen = 0;
        for (auto i : cut) seen |= dag.clusters[i].material_slot == 17u ? 1 : 2;
        if (seen != 3 || count_cut_boundary_edges(mesh, dag, cut)) return false;
    }
    keys.pop_back();
    if (Run(mesh, params, dag, errors, keys) || !dag.empty()) return false;

    ProcessableScene scene;
    scene.lods.resize(1);
    auto& parts = scene.lods[0].meshes;
    for (u32 i=0; i<2; ++i) {
        auto part = make_uv_sphere(16,16);
        for (auto& p : part.positions) p.x += i * 4.f;
        part.material_idx = i;
        parts.push_back(std::move(part));
    }
    pipeline::Config cfg;
    cfg.enable_remesh = cfg.enable_lod = false;
    cfg.merge_dag_materials = cfg.enable_cluster_dag = true;
    pipeline::Result result;
    auto bad = scene;
    bad.lods[0].meshes[1].uv_sets.clear();
    pipeline::Run(std::move(bad), cfg, result);
    if (!result.packed.empty()) return false;
    pipeline::Run(std::move(scene), cfg, result);
    if (result.packed.size()!=1) return false;
    const auto& merged = result.packed[0].cluster_dag;
    u32 seen=0;
    for (const auto& c : merged.clusters) {
        if (c.material_slot>1 || c.page_hint!=c.group_id+1) return false;
        seen |= 1u << c.material_slot;
    }
    return seen==3;
}

int main() {
    struct Case { const char* name; bool (*fn)(); };
    const Case cases[] = {
        {"open_material_cuts",          test_open_material_cuts},
        {"material_cuts",               test_material_cuts},
        {"caps_and_convergence",        test_caps_and_convergence},
        {"watertight_cuts",             test_watertight_cuts},
        {"monotonicity_and_containment",test_monotonicity_and_containment},
        {"adaptive_fanout_equivalence", test_adaptive_fanout_equivalence},
        {"edge_cases",                  test_edge_cases},
        {"blob_roundtrip_and_compat",   test_blob_roundtrip_and_compat},
        {"page_index_bounds",           test_page_index_bounds},
        {"advice_boundaries",           test_advice_boundaries},
        {"attribute_advice",            test_attribute_advice},
        {"vertex_pages",                test_vertex_pages},
        {"ortho_shadow_and_bistro_meta",test_ortho_shadow_and_bistro_metadata},
    };

    int failed = 0;
    for (const auto& tc : cases) {
        std::cout << "[RUN ] " << tc.name << "\n";
        if (tc.fn()) {
            std::cout << "[PASS] " << tc.name << "\n";
        } else {
            std::cerr << "[FAIL] " << tc.name << "\n";
            ++failed;
        }
    }
    content::shutdown();
    return failed == 0 ? 0 : 1;
}

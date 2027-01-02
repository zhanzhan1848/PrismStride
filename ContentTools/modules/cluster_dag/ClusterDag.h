#pragma once

// Offline ClusterGroup DAG + 4-way BVH builder (meshoptimizer v1.0).
//
// Produces a crack-free hierarchical Cluster LOD DAG and a 4-way BVH
// (PackedHierarchyNode) explicitly laid out for UE 5.9-style Adaptive Fanout
// GPU traversal (workgroup_size = 64, fanout = 4, max_levels_per_dispatch = 3).
//
// All wire/GPU structs below use explicit fixed-width POD arrays (no platform
// SIMD alignment drift) and are locked by static_assert.

#include "common/ProcessableMesh.h"
#include "common/ErrorReport.h"

#include <cfloat>
#include <vector>

namespace prism::tools::cluster_dag {

constexpr u32 kClusterDagMagic           = 0x47414443u;  // "CDAG"
constexpr u32 kClusterDagVersion         = 1u;
constexpr u32 kHierarchyFanout           = 4u;
constexpr u32 kInvalidRef                = 0xFFFFFFFFu;
constexpr u32 kMaxLeafClustersPerSlot    = 127u;         // 7-bit leaf count

constexpr u32 kClusterFlagLeaf           = 1u << 0;
constexpr u32 kClusterFlagTerminal       = 1u << 1;
constexpr u32 kClusterFlagSloppyFallback = 1u << 2;

// Precomputed triangle-count draw buckets to eliminate fixed 384-vertex-slot
// waste (Bistro M6 finding: 23.19 ms -> 3.75 ms potential).
// Stored in DagClusterWire::flags bits [10:8].
constexpr u32 kTriBucketCount            = 5u;
constexpr u32 kTriBucketMaxTris[kTriBucketCount]  = { 8u, 16u, 32u, 64u, 128u };
constexpr u32 kTriBucketMaxVerts[kTriBucketCount] = { 24u, 48u, 96u, 192u, 384u };
constexpr u32 kClusterTriBucketShift     = 8u;
constexpr u32 kClusterTriBucketMask      = 0x7u << kClusterTriBucketShift;

inline constexpr u32 ComputeTriBucket(u32 triangle_count) noexcept {
    if (triangle_count <= 8u)  return 0u;
    if (triangle_count <= 16u) return 1u;
    if (triangle_count <= 32u) return 2u;
    if (triangle_count <= 64u) return 3u;
    return 4u;
}

inline constexpr u32 DecodeClusterTriBucket(u32 flags) noexcept {
    const u32 b = (flags & kClusterTriBucketMask) >> kClusterTriBucketShift;
    return b < kTriBucketCount ? b : (kTriBucketCount - 1u);
}

constexpr u32 kDagBuildFlagSpatial       = 1u << 0;
constexpr u32 kDagBuildFlagRegularize    = 1u << 1;
constexpr u32 kDagBuildFlagRtProfile     = 1u << 2;
constexpr u32 kDagBuildFlagGroupPages    = 1u << 3; // v1 extension, no wire size change

// Bit packing for PackedHierarchyChild::child_ref:
//   bit 31      : is_leaf (1 = leaf cluster range, 0 = internal node index)
//   bits 30..24 : cluster_count (1..127 for leaf; 0 for internal)
//   bits 23..0  : node_index (internal) or first_cluster (leaf)
//   0xFFFFFFFFu : empty / unused child slot
inline constexpr u32 PackInternalChildRef(u32 node_index) noexcept {
    return node_index & 0x00FFFFFFu;
}

inline constexpr u32 PackLeafChildRef(u32 first_cluster, u32 cluster_count) noexcept {
    return (1u << 31) | ((cluster_count & 0x7Fu) << 24) | (first_cluster & 0x00FFFFFFu);
}

inline constexpr bool IsEmptyChildRef(u32 ref) noexcept {
    return ref == kInvalidRef;
}

inline constexpr bool IsLeafChildRef(u32 ref) noexcept {
    return ref != kInvalidRef && (ref & (1u << 31)) != 0u;
}

inline constexpr u32 ChildRefIndex(u32 ref) noexcept {
    return ref & 0x00FFFFFFu;
}

inline constexpr u32 LeafChildRefCount(u32 ref) noexcept {
    return (ref >> 24) & 0x7Fu;
}

// 48 bytes = 3 x vec4 (16-byte aligned across WGSL / HLSL / MSL / GLSL).
struct PackedHierarchyChild {
    f32 lod_center[3];        // 0..11   Conservative LOD bounding sphere center
    f32 lod_radius;           // 12..15  Conservative LOD bounding sphere radius

    f32 box_center[3];        // 16..27  Tight culling AABB center (frustum + HZB)
    f32 max_parent_lod_error; // 28..31  Max parent simplification error in subtree (FLT_MAX if terminal)

    f32 box_extent[3];        // 32..43  Tight culling AABB half-extent
    u32 child_ref;            // 44..47  Packed child reference or kInvalidRef
};
static_assert(sizeof(PackedHierarchyChild) == 48, "PackedHierarchyChild wire size drift");

// 192 bytes = 12 x vec4 (3 x 64B cache lines), fixed 4-way fanout.
struct PackedHierarchyNode {
    PackedHierarchyChild children[kHierarchyFanout];
};
static_assert(sizeof(PackedHierarchyNode) == 192, "PackedHierarchyNode wire size drift");

// 32 bytes = 2 x vec4.
struct ClusterGroupWire {
    f32 lod_center[3];     // 0..11   Merged conservative bounding sphere center
    f32 lod_radius;        // 12..15  Merged conservative bounding sphere radius
    f32 simplified_error;  // 16..19  Monotonic simplification error (FLT_MAX for terminal groups)
    u32 depth;             // 20..23  DAG level (0 = finest leaf level)
    u32 first_cluster;     // 24..27  First cluster index in DagClusterWire[]
    u32 cluster_count;     // 28..31  Number of clusters in this group
};
static_assert(sizeof(ClusterGroupWire) == 32, "ClusterGroupWire wire size drift");

// 80 bytes = 5 x vec4.
struct DagClusterWire {
    u32 vertex_offset;     // 0..3    Offset into cluster_vertices[]
    u32 triangle_offset;   // 4..7    4-byte-aligned byte offset into cluster_triangles[]
    u32 vertex_count;      // 8..11   <= 256
    u32 triangle_count;    // 12..15  <= 128

    u32 group_id;          // 16..19  Owning ClusterGroupWire index (G_self)
    u32 refined_group_id;  // 20..23  Finer source group (G_refined), or kInvalidRef for leaves
    u32 material_slot;     // 24..27  Submesh material index (Phase 2 multi-material ready)
    u32 flags;             // 28..31  kClusterFlag*

    f32 bounds_center[3];  // 32..43  Tight geometric bounding sphere center (culling)
    f32 bounds_radius;     // 44..47  Tight geometric bounding sphere radius

    f32 cone_apex[3];      // 48..59  Normal cone apex
    f32 cone_cutoff;       // 60..63  sin(half_angle); >= 1 disables backface cull

    f32 cone_axis[3];      // 64..75  Normal cone axis
    u32 page_hint;         // 76..79  Geometry-local group_id + 1, zero for older v1 assets
};
static_assert(sizeof(DagClusterWire) == 80, "DagClusterWire wire size drift");

// Complete offline ClusterGroup DAG + 4-way BVH payload for one mesh.
// Carries authoritative geometry_digest + mesh local AABB + triangle-bucket
// histogram so runtime culling, shadow cascades, BLAS, and CardBake share one
// source of truth instead of rebuilding duplicate bounds/digests.
struct ClusterDagData {
    u32                                 flags{0};
    u32                                 max_depth{0};
    u64                                 geometry_digest{0};
    f32                                 mesh_aabb_min[3]{0.f, 0.f, 0.f};
    f32                                 mesh_aabb_max[3]{0.f, 0.f, 0.f};
    u32                                 tri_bucket_counts[kTriBucketCount]{};
    utl::vector<PackedHierarchyNode>    nodes;
    utl::vector<ClusterGroupWire>       groups;
    utl::vector<DagClusterWire>         clusters;
    utl::vector<u32>                    cluster_vertices;
    utl::vector<u8>                     cluster_triangles;

    bool empty() const noexcept { return clusters.empty(); }
};

struct Params {
    // Confirmed default: 128 vertices / 128 triangles (meshopt clusterlod default).
    u32  max_vertices{128};
    u32  min_triangles{42};
    u32  max_triangles{128};

    // Target clusters per ClusterGroup (meshopt_partitionClusters).
    u32  partition_size{16};
    // Max clusters referenced by a single 4-way BVH leaf slot (1..127).
    u32  max_leaf_clusters_per_slot{32};

    bool cluster_spatial{false};
    bool partition_spatial{true};
    bool partition_sort{true};
    bool optimize_clusters{true};

    bool simplify_permissive{true};
    bool simplify_fallback_permissive{false};
    bool simplify_fallback_sloppy{true};
    bool simplify_regularize{false};

    f32  cluster_split_factor{2.0f};
    f32  cluster_fill_weight{0.5f};

    f32  simplify_ratio{0.5f};
    f32  simplify_threshold{0.85f};
    f32  simplify_error_merge_previous{1.0f};
    f32  simplify_error_merge_additive{0.0f};
    f32  simplify_error_factor_sloppy{2.0f};
    f32  normal_attribute_weight{0.5f};
};

// Rotationally-invariant conservative screen-space error projection (0..1;
// multiply by viewport height in pixels for pixel error).
// proj_y = projection[1][1] = cot(fovy / 2); z_near > 0.
f32 ComputeProjectedError(const f32 center[3], f32 radius, f32 error,
                          const f32 cam_pos[3], f32 proj_y, f32 z_near) noexcept;

// Orthographic projection error (in shadow texels) for directional CSM cascades:
// world_units_per_texel = cascade_world_extent / shadow_map_resolution.
f32 ComputeOrthoProjectedError(f32 error, f32 world_units_per_texel) noexcept;

// Build the ClusterGroup DAG and 4-way BVH for `m`.
// Returns false with Warning/Error in `errors` on empty or invalid input.
bool Run(const ProcessableMesh& m, const Params& params,
         ClusterDagData& out,
         utl::vector<ErrorReport>& errors,
         const std::vector<u32>& triangle_slots = {});

// Build (or rebuild) `dag.nodes` as a BFS-ordered 4-way BVH over `dag.groups`
// and `dag.clusters`. Called automatically by Run().
bool Build4WayBvh(ClusterDagData& dag, const ProcessableMesh& mesh,
                  u32 max_leaf_clusters_per_slot = 32);

// Reference brute-force linear DAG cut evaluation (ground truth for tests).
void ExtractDagCutLinear(const ClusterDagData& dag,
                         const f32 cam_pos[3], f32 proj_y, f32 z_near,
                         f32 error_threshold,
                         utl::vector<u32>& out_clusters);

// CPU simulation of UE 5.9 Adaptive Fanout 4-way BVH traversal
// (workgroup_size = 64, fanout = 4, max_levels_per_dispatch = 3).
// Must produce the exact same cluster set as ExtractDagCutLinear.
void Traverse4WayBvhAdaptive(const ClusterDagData& dag,
                             const f32 cam_pos[3], f32 proj_y, f32 z_near,
                             f32 error_threshold,
                             u32 thread_budget,
                             utl::vector<u32>& out_clusters,
                             u32* out_dispatches = nullptr,
                             u32* out_nodes_visited = nullptr);

// Orthographic (CSM shadow cascade) 4-way BVH traversal selecting per-cascade
// clusters and LOD independently by shadow texel error threshold.
void Traverse4WayBvhOrtho(const ClusterDagData& dag,
                          f32 world_units_per_texel,
                          f32 texel_error_threshold,
                          u32 thread_budget,
                          utl::vector<u32>& out_clusters,
                          u32* out_dispatches = nullptr,
                          u32* out_nodes_visited = nullptr);

}  // namespace prism::tools::cluster_dag

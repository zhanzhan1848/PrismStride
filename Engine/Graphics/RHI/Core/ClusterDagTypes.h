#pragma once

// Wire-identical runtime structures for the offline ClusterGroup DAG + 4-way BVH
// ("CDAG" v1) blob section produced by ContentTools/modules/cluster_dag.
// All GPU/wire structs use explicit fixed-width POD arrays (no SIMD alignment
// drift across macOS/Windows/WASM) and are locked by static_assert.

#include "CommonHeaders.h"
#include "Utilities/MathAccess.h"
#include "Utilities/Vector.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include "ClusterDagFile.h"

namespace prism::graphics::rhi {

constexpr u32 kClusterDagFlag           = 0x100u;        // elements_type bit flag
constexpr u32 kClusterDagMagic          = 0x47414443u;  // "CDAG"
constexpr u32 kClusterDagVersion        = 1u;
constexpr u32 kClusterDagFanout         = 4u;
constexpr u32 kClusterDagInvalidRef     = 0xFFFFFFFFu;
constexpr u32 kClusterDagTriBucketCount = 5u;
constexpr u32 kDagBuildFlagGroupPages   = 1u << 3; // v1, page_hint == group_id + 1

constexpr u32 kDagClusterFlagLeaf           = 1u << 0;
constexpr u32 kDagClusterFlagTerminal       = 1u << 1;
constexpr u32 kDagClusterFlagSloppyFallback = 1u << 2;
constexpr u32 kDagClusterTriBucketShift     = 8u;
constexpr u32 kDagClusterTriBucketMask      = 0x7u << kDagClusterTriBucketShift;

// 48 bytes = 3 x vec4 (matches ContentTools::cluster_dag::PackedHierarchyChild)
struct RHIDagHierarchyChild {
    f32 lod_center[3];        // 0..11   Conservative LOD bounding sphere center
    f32 lod_radius;           // 12..15  Conservative LOD bounding sphere radius

    f32 box_center[3];        // 16..27  Tight culling AABB center (local space)
    f32 max_parent_lod_error; // 28..31  Max parent simplification error in subtree

    f32 box_extent[3];        // 32..43  Tight culling AABB half-extent (local space)
    u32 child_ref;            // 44..47  Bit 31=is_leaf, 30..24=count, 23..0=idx, or 0xFFFFFFFF
};
static_assert(sizeof(RHIDagHierarchyChild) == 48, "RHIDagHierarchyChild wire size drift");

// 192 bytes = 12 x vec4 (matches ContentTools::cluster_dag::PackedHierarchyNode)
struct RHIDagHierarchyNode {
    RHIDagHierarchyChild children[kClusterDagFanout];
};
static_assert(sizeof(RHIDagHierarchyNode) == 192, "RHIDagHierarchyNode wire size drift");

// 32 bytes = 2 x vec4 (matches ContentTools::cluster_dag::ClusterGroupWire)
struct RHIDagClusterGroup {
    f32 lod_center[3];        // 0..11
    f32 lod_radius;           // 12..15
    f32 simplified_error;     // 16..19  Monotonic error (FLT_MAX for terminal groups)
    u32 depth;                // 20..23  DAG level (0 = finest leaf level)
    u32 first_cluster;        // 24..27  First cluster index in geometry-local clusters[]
    u32 cluster_count;        // 28..31
};
static_assert(sizeof(RHIDagClusterGroup) == 32, "RHIDagClusterGroup wire size drift");

// 80 bytes = 5 x vec4 (matches ContentTools::cluster_dag::DagClusterWire)
struct RHIDagCluster {
    u32 vertex_offset;        // 0..3
    u32 triangle_offset;      // 4..7
    u32 vertex_count;         // 8..11
    u32 triangle_count;       // 12..15

    u32 group_id;             // 16..19  Owning group (G_self)
    u32 refined_group_id;     // 20..23  Finer source group (G_refined), or 0xFFFFFFFF for leaves
    u32 material_slot;        // 24..27
    u32 flags;                // 28..31  kDagClusterFlag* + tri_bucket in bits [10:8]

    f32 bounds_center[3];     // 32..43
    f32 bounds_radius;        // 44..47

    f32 cone_apex[3];         // 48..59
    f32 cone_cutoff;          // 60..63

    f32 cone_axis[3];         // 64..75
    u32 page_hint;            // 76..79
};
static_assert(sizeof(RHIDagCluster) == 80, "RHIDagCluster wire size drift");

// 16 bytes = 1 x vec4<u32> (compact GPU metadata paired 1:1 with global_meshlet_buffer_)
struct RHIDagClusterMeta {
    u32 group_id;             // geometry-local group index (+ instance group_base)
    u32 refined_group_id;     // geometry-local refined group index, or 0xFFFFFFFF
    u32 flags;                // kDagClusterFlag* + tri_bucket in bits [10:8]
    u32 material_slot;        // original model-local slot, not a GPU material ID
};
static_assert(sizeof(RHIDagClusterMeta) == 16, "RHIDagClusterMeta GPU size drift");

// 32 bytes = 2 x vec4<u32> (1 entry per scene instance in global_dag_buffer_)
struct RHIDagInstanceMeta {
    u32 root_node_index;      // global index in dag_nodes[], or 0xFFFFFFFF if non-DAG
    u32 node_base;            // base index in dag_nodes[] for this instance's geometry
    u32 group_base;           // base index in dag_groups[]
    u32 cluster_base;         // base index in global_meshlet_buffer_ & dag_cluster_meta[]
    u32 cluster_count;        // total DAG clusters (or flat leaf count for non-DAG)
    u32 node_count;           // total BVH4 nodes for this geometry
    u32 max_depth;            // max DAG depth
    u32 flags;                // bit 0 = has_dag
};
static_assert(sizeof(RHIDagInstanceMeta) == 32, "RHIDagInstanceMeta GPU size drift");

class DagPageSource;

struct RHIClusterDagData {
    u32                              flags{0};
    u32                              max_depth{0};
    u64                              geometry_digest{0};
    f32                              mesh_aabb_min[3]{0.f, 0.f, 0.f};
    f32                              mesh_aabb_max[3]{0.f, 0.f, 0.f};
    u32                              tri_bucket_counts[kClusterDagTriBucketCount]{};
    utl::vector<RHIDagHierarchyNode> nodes;
    utl::vector<RHIDagClusterGroup>  groups;
    utl::vector<RHIDagCluster>       clusters;
    utl::vector<u32>                 cluster_vertices;
    utl::vector<u8>                  cluster_triangles;
    // When present, the two payload vectors stay empty. Clusters retain their
    // geometry-local offsets, including padding between triangle ranges.
    std::shared_ptr<const DagPageSource> page_source;

    [[nodiscard]] bool HasDag() const noexcept {
        return !nodes.empty() && !groups.empty() && !clusters.empty();
    }

    // Depth-0 leaf clusters are emitted first and contiguously at [0..leaf_count-1].
    [[nodiscard]] u32 LeafClusterCount() const noexcept {
        u32 n = 0;
        while (n < clusters.size() && (clusters[n].flags & kDagClusterFlagLeaf) != 0u) {
            ++n;
        }
        return n > 0u ? n : static_cast<u32>(clusters.size());
    }
};

// The v1 arrays are already grouped. A page consists of two contiguous file
// ranges, one in each array. Keep only counts for per-cluster validation after
// the scene parser releases its view, never pointers into transient blob data.
class DagPageSource {
    struct Range {
        u32 first_cluster, cluster_count;
        u32 first_vertex, vertex_count;
        u32 first_triangle, triangle_bytes;
    };
    struct Counts { u16 vertices, triangles; };
    std::shared_ptr<const DagPageFile> file_;
    u64 vertices_offset_{}, triangles_offset_{};
    u32 position_count_{}, vertex_count_{}, triangle_bytes_{};
    std::vector<Range> ranges_;
    std::vector<Counts> counts_;
public:
    [[nodiscard]] u32 VertexCount() const { return vertex_count_; }
    [[nodiscard]] u32 TriangleBytes() const { return triangle_bytes_; }

    // Reject malformed or overlapping page metadata before making any page
    // available. The same checks apply to an eager load of a newly cooked v1.
    static bool Initialize(RHIClusterDagData& dag, const std::shared_ptr<const DagPageFile>& file,
                           u64 verticesOffset, u32 vertexCount, u32 triangleBytes, u32 positionCount) {
        if (!dag.HasDag() || !positionCount) return false;
        std::shared_ptr<DagPageSource> source;
        if (file) {
            source = std::make_shared<DagPageSource>();
            source->file_ = file;
            source->vertices_offset_ = verticesOffset;
            source->triangles_offset_ = verticesOffset + u64(vertexCount) * sizeof(u32);
            source->vertex_count_ = vertexCount;
            source->triangle_bytes_ = triangleBytes;
            source->position_count_ = positionCount;
            source->ranges_.reserve(dag.groups.size());
            source->counts_.reserve(dag.clusters.size());
        }
        u32 nextCluster = 0;
        u64 nextV = 0, nextT = 0;
        for (u32 i = 0; i < dag.groups.size(); ++i) {
            const auto& g = dag.groups[i];
            if (!g.cluster_count || g.first_cluster != nextCluster ||
                u64(g.first_cluster) + g.cluster_count > dag.clusters.size()) return false;
            const auto& first = dag.clusters[g.first_cluster];
            for (u32 j = 0; j < g.cluster_count; ++j) {
                const auto& c = dag.clusters[nextCluster++];
                if (c.group_id != i || c.page_hint != i + 1u ||
                    !c.vertex_count || c.vertex_count > 256u || !c.triangle_count || c.triangle_count > 128u ||
                    c.vertex_offset != nextV || c.triangle_offset != nextT ||
                    (c.refined_group_id != kClusterDagInvalidRef &&
                     (c.refined_group_id >= dag.groups.size() ||
                      dag.groups[c.refined_group_id].depth >= g.depth))) return false;
                nextV += c.vertex_count;
                nextT += (3u * c.triangle_count + 3u) & ~3u;
                if (nextV > vertexCount || nextT > triangleBytes) return false;
                if (source) source->counts_.push_back({u16(c.vertex_count), u16(c.triangle_count)});
            }
            if (source) source->ranges_.push_back({
                g.first_cluster, g.cluster_count, first.vertex_offset, u32(nextV - first.vertex_offset),
                first.triangle_offset, u32(nextT - first.triangle_offset)});
        }
        if (nextCluster != dag.clusters.size() || nextV != vertexCount || nextT != triangleBytes) return false;
        dag.page_source = std::move(source);
        return true;
    }

    // Each successful call publishes exactly one group. A short read or bad
    // index leaves the caller's last good page intact.
    [[nodiscard]] bool ReadGroup(u32 localGroup, std::vector<u32>& vertices,
                                 std::vector<u8>& triangles) const {
        if (localGroup >= ranges_.size()) return false;
        const auto& r = ranges_[localGroup];
        std::vector<u32> v(r.vertex_count);
        std::vector<u8> t(r.triangle_bytes);
        if (!ReadPayload(r, v.data(), t.data())) return false;
        vertices.swap(v);
        triangles.swap(t);
        return true;
    }

    // Runtime streaming uses exact-sized owning storage. Keep the wire
    // reader usable by the C++17 offline tools without importing the RHI
    // stream's C++20 views or asynchronous job types.
    template<class Payload>
    [[nodiscard]] bool ReadGroup(u32 localGroup, Payload& output) const {
        if (localGroup >= ranges_.size()) return false;
        const auto& r = ranges_[localGroup];
        Payload temp;
        temp.Allocate(r.vertex_count, r.triangle_bytes);
        if (!ReadPayload(r, temp.indices.data(), temp.triangles.data())) return false;
        output = std::move(temp);
        return true;
    }

    [[nodiscard]] bool IsGroupCold(u32 local) const {
        return local < ranges_.size() &&
               file_->IsCold(vertices_offset_ + u64(ranges_[local].first_vertex) * sizeof(u32));
    }

    // Cold reads may skip cached or unselected groups. Only coalesce the
    // advice on their backing VM pages, never the reads across those gaps.
    template<class Visit, class Issue>
    void VisitAdviceRanges(u64 pageBytes, Visit visit, Issue issue, bool refsOnly = false) const {
        DagPageFile::VisitAdviceRanges(pageBytes, [&](u32 stream, auto emit) {
            if (stream && refsOnly) return true;
            return visit([&](u32 first, u32 count) {
                if (!count || first >= ranges_.size() || count > ranges_.size() - first) return false;
                const auto& a = ranges_[first];
                const auto& b = ranges_[first + count - 1];
                if (stream) return emit(triangles_offset_ + a.first_triangle,
                                        u64(b.first_triangle) + b.triangle_bytes - a.first_triangle);
                return emit(vertices_offset_ + u64(a.first_vertex) * sizeof(u32),
                            (u64(b.first_vertex) + b.vertex_count - a.first_vertex) * sizeof(u32));
            });
        }, issue);
    }

    template<class Visit>
    void AdviseGroups(Visit visit, bool refsOnly = false) const {
        VisitAdviceRanges(DagPageFile::AdvicePageBytes(), visit,
            [&](u64 begin, u64 length) { file_->Advise(begin, length); }, refsOnly);
    }

    u32 PackedTriangleBytes(u32 local) const {
        if (local >= ranges_.size()) return 0;
        const auto& r = ranges_[local];
        u32 bytes = 0;
        for (u32 i = 0; i < r.cluster_count; ++i) bytes += 3u * counts_[r.first_cluster + i].triangles;
        return bytes;
    }

    // Initialize proved both arrays are contiguous in local group order.
    // Keep independent ownership so evicting a single group frees its bytes.
    template<class Payload>
    [[nodiscard]] bool ReadAdjacent(u32 first, u32 count, Payload* const* output,
                                    const u8* packed = nullptr, size_t available = 0) const {
        constexpr u32 cap = DagPageFile::MaxReadBlocks;
        if (!output || !count || count > cap || first >= ranges_.size() ||
            count > ranges_.size() - first) return false;
        Payload pending[cap];
        DagPageFile::ReadBlock vertices[cap], triangles[cap];
        const auto* ranges = ranges_.data() + first;
        for (u32 i = 0; i < count; ++i) {
            if (!output[i]) return false;
            const auto& r = ranges[i];
            pending[i].Allocate(r.vertex_count, r.triangle_bytes);
            vertices[i] = {pending[i].indices.data(), size_t(r.vertex_count) * sizeof(u32)};
            triangles[i] = {pending[i].triangles.data(), r.triangle_bytes};
        }
        if (!file_->ReadBlocks(vertices_offset_ + u64(ranges->first_vertex) * sizeof(u32), vertices, count))
            return false;
        if (packed) {
            // Completed static banks retain local triangle bytes. Their
            // padding is per mesh, while disk pages align every cluster.
            for (u32 i = 0; i < count; ++i) {
                const auto& r = ranges[i];
                u32 dst = 0;
                for (u32 j = 0; j < r.cluster_count; ++j) {
                    const u32 bytes = 3u * counts_[r.first_cluster + j].triangles;
                    if (bytes > available) return false;
                    std::memcpy(pending[i].triangles.data() + dst, packed, bytes);
                    packed += bytes;
                    available -= bytes;
                    dst += (bytes + 3u) & ~3u;
                }
            }
        } else if (!file_->ReadBlocks(triangles_offset_ + ranges->first_triangle, triangles, count))
            return false;
        for (u32 i = 0; i < count; ++i)
            if (!ValidPayload(ranges[i], pending[i].indices.data(), pending[i].triangles.data())) return false;
        for (u32 i = 0; i < count; ++i) *output[i] = std::move(pending[i]);
        return true;
    }

private:
    // Both index formats are unsigned. Check two NEON vectors per batch
    // without alignment assumptions, then only the live tail (no padding).
    template<class T>
    static bool ValidRefs(const T* refs, u32 count, u32 limit) {
        u32 i = 0;
#if defined(__clang__) && defined(__aarch64__) && defined(__ARM_NEON)
#if __has_attribute(ext_vector_type) && __has_builtin(__builtin_reduce_max)
        constexpr u32 n = 32 / sizeof(T);
        using Batch = T __attribute__((ext_vector_type(n)));
        for (; count - i >= n; i += n) {
            Batch values;
            std::memcpy(&values, refs + i, sizeof(values));
            if (__builtin_reduce_max(values) >= limit) return false;
        }
#endif
#endif
        for (; i < count; ++i) if (refs[i] >= limit) return false;
        return true;
    }

    bool ReadPayload(const Range& r, u32* indices, u8* triangleData) const {
        if (!file_->ReadAt(vertices_offset_ + u64(r.first_vertex) * sizeof(u32),
                           indices, size_t(r.vertex_count) * sizeof(u32)) ||
            !file_->ReadAt(triangles_offset_ + r.first_triangle, triangleData, r.triangle_bytes)) return false;
        return ValidPayload(r, indices, triangleData);
    }

    bool ValidPayload(const Range& r, const u32* indices, const u8* triangleData) const {
        if (!ValidRefs(indices, r.vertex_count, position_count_)) return false;
        size_t offset = 0;
        for (u32 j = 0; j < r.cluster_count; ++j) {
            const auto& counts = counts_[r.first_cluster + j];
            const u32 bytes = 3u * counts.triangles;
            // With 256 local vertices every possible byte is valid.
            if (counts.vertices < 256 && !ValidRefs(triangleData + offset, bytes, counts.vertices))
                return false;
            offset += (bytes + 3u) & ~3u;
        }
        return true;
    }
};

// Parse or skip a trailing "CDAG" section from [cursor, end).
// When `out` is nullptr, validates the 12-byte header and skips payload cleanly.
// On failure returns false and leaves `cursor` unchanged.
inline bool ParseClusterDagSection(const u8*& cursor, const u8* end,
                                   RHIClusterDagData* out,
                                   const std::shared_ptr<const DagPageFile>& file = {},
                                   u64 sectionOffset = 0, u32 positionCount = UINT32_MAX) {
    if (!cursor || !end || end < cursor || static_cast<size_t>(end - cursor) < 12u) {
        return false;
    }
    const u8* p = cursor;
    auto readU32 = [&](u32& v) -> bool {
        if (static_cast<size_t>(end - p) < sizeof(u32)) return false;
        std::memcpy(&v, p, sizeof(u32));
        p += sizeof(u32);
        return true;
    };

    u32 magic = 0, version = 0, sectionBytes = 0;
    if (!readU32(magic) || magic != kClusterDagMagic ||
        !readU32(version) || !readU32(sectionBytes)) {
        return false;
    }
    if (sectionBytes > static_cast<size_t>(end - p)) {
        return false;
    }
    const u8* payloadEnd = p + sectionBytes;

    if (!out || version != kClusterDagVersion) {
        if (out) *out = RHIClusterDagData{};
        cursor = payloadEnd;
        return true;
    }

    auto readInPayload = [&](void* dst, size_t bytes) -> bool {
        if (bytes > static_cast<size_t>(payloadEnd - p)) return false;
        if (bytes > 0) {
            std::memcpy(dst, p, bytes);
            p += bytes;
        }
        return true;
    };
    auto readU32InPayload = [&](u32& v) -> bool {
        return readInPayload(&v, sizeof(u32));
    };

    RHIClusterDagData parsed{};
    u32 nodeCount = 0, groupCount = 0, clusterCount = 0, vertCount = 0, triBytes = 0;
    if (!readU32InPayload(parsed.flags) ||
        !readU32InPayload(parsed.max_depth) ||
        !readU32InPayload(nodeCount) ||
        !readU32InPayload(groupCount) ||
        !readU32InPayload(clusterCount) ||
        !readU32InPayload(vertCount) ||
        !readU32InPayload(triBytes) ||
        !readInPayload(&parsed.geometry_digest, sizeof(u64)) ||
        !readInPayload(parsed.mesh_aabb_min, sizeof(f32) * 3) ||
        !readInPayload(parsed.mesh_aabb_max, sizeof(f32) * 3) ||
        !readInPayload(parsed.tri_bucket_counts, sizeof(u32) * kClusterDagTriBucketCount)) {
        return false;
    }

    // Defensive caps matching 24-bit PackedHierarchyChild::child_ref limits.
    if (nodeCount > 0x00FFFFFFu || groupCount > 0x00FFFFFFu || clusterCount > 0x00FFFFFFu) {
        return false;
    }
    const u64 needBytes =
        u64(nodeCount) * sizeof(RHIDagHierarchyNode) +
        u64(groupCount) * sizeof(RHIDagClusterGroup) +
        u64(clusterCount) * sizeof(RHIDagCluster) +
        u64(vertCount) * sizeof(u32) +
        u64(triBytes);
    if (needBytes != static_cast<u64>(payloadEnd - p)) {
        return false;
    }

    parsed.nodes.resize(nodeCount);
    parsed.groups.resize(groupCount);
    parsed.clusters.resize(clusterCount);
    if (!readInPayload(parsed.nodes.data(), size_t(nodeCount) * sizeof(RHIDagHierarchyNode)) ||
        !readInPayload(parsed.groups.data(), size_t(groupCount) * sizeof(RHIDagClusterGroup)) ||
        !readInPayload(parsed.clusters.data(), size_t(clusterCount) * sizeof(RHIDagCluster))) return false;

    if (parsed.flags & kDagBuildFlagGroupPages) {
        if (file && (positionCount == UINT32_MAX || sectionOffset > file->Size() ||
                     u64(payloadEnd - cursor) > file->Size() - sectionOffset)) return false;
        if (!DagPageSource::Initialize(parsed, file, sectionOffset + u64(p - cursor),
                                       vertCount, triBytes, positionCount)) return false;
    }
    if (!parsed.page_source) {
        parsed.cluster_vertices.resize(vertCount);
        parsed.cluster_triangles.resize(triBytes);
        if (!readInPayload(parsed.cluster_vertices.data(), size_t(vertCount) * sizeof(u32)) ||
            !readInPayload(parsed.cluster_triangles.data(), size_t(triBytes)) ||
            p != payloadEnd) return false;
    }

    *out = std::move(parsed);
    cursor = payloadEnd;
    return true;
}

// Conservative orthographic projected error (in shadow-map texels).
// Matches ContentTools/modules/cluster_dag/ClusterDag.cpp::ComputeOrthoProjectedError
// when max_scale == 1.0f, scaling geometry-local error by the instance's max axis scale.
[[nodiscard]] inline f32 ComputeDagOrthoProjectedError(f32 local_error,
                                                       f32 max_scale,
                                                       f32 world_units_per_texel) noexcept {
    if (local_error >= 1.0e30f) return 1.0e38f;
    if (local_error <= 0.0f || max_scale <= 0.0f) return 0.0f;
    const f32 denom = world_units_per_texel > 1e-7f ? world_units_per_texel : 1e-7f;
    return (local_error * max_scale) / denom;
}

// Derive conservative world_units_per_texel from an orthographic light view-projection
// matrix and shadow map resolution. Returns 0.0f for perspective or degenerate matrices.
[[nodiscard]] inline f32 ExtractOrthoWorldUnitsPerTexel(const prism::math::m4x4& vp,
                                                         u32 shadow_map_resolution) noexcept {
    if (shadow_map_resolution == 0u) return 0.0f;
    const f32 r3x = prism::math::elem(vp, 0, 3);
    const f32 r3y = prism::math::elem(vp, 1, 3);
    const f32 r3z = prism::math::elem(vp, 2, 3);
    const f32 r3w = std::fabs(prism::math::elem(vp, 3, 3));
    if (std::fabs(r3x) + std::fabs(r3y) + std::fabs(r3z) > 1e-4f || r3w <= 1e-5f) {
        return 0.0f;
    }
    const f32 r0x = prism::math::elem(vp, 0, 0);
    const f32 r0y = prism::math::elem(vp, 1, 0);
    const f32 r0z = prism::math::elem(vp, 2, 0);
    const f32 r1x = prism::math::elem(vp, 0, 1);
    const f32 r1y = prism::math::elem(vp, 1, 1);
    const f32 r1z = prism::math::elem(vp, 2, 1);
    const f32 sx = std::sqrt(r0x * r0x + r0y * r0y + r0z * r0z) / r3w;
    const f32 sy = std::sqrt(r1x * r1x + r1y * r1y + r1z * r1z) / r3w;
    const f32 max_axis_scale = sx > sy ? sx : sy;
    if (max_axis_scale <= 1e-7f) return 0.0f;
    return 2.0f / (max_axis_scale * static_cast<f32>(shadow_map_resolution));
}

// Iterative top-down 4-way BVH traversal + exact watertight DAG cut for
// orthographic shadow cascades (matches ContentTools::cluster_dag::Traverse4WayBvhOrtho).
// `aabb_visible(box_center[3], box_extent[3])` performs conservative frustum pruning.
// `emit_cluster(global_meshlet_id)` is called for every cluster on the watertight cut.
// Returns the number of internal BVH4 nodes visited.
template <typename AabbVisibleFn, typename EmitClusterFn>
inline u32 TraverseDagBvh4Ortho(const RHIDagHierarchyNode* nodes, u32 node_count,
                                const RHIDagClusterGroup* groups, u32 group_count,
                                const RHIDagClusterMeta* cluster_meta, u32 cluster_count,
                                const RHIDagInstanceMeta& inst_meta,
                                f32 max_scale,
                                f32 world_units_per_texel,
                                f32 texel_error_threshold,
                                utl::vector<u32>& scratch_stack,
                                AabbVisibleFn&& aabb_visible,
                                EmitClusterFn&& emit_cluster,
                                const u32* group_resident = nullptr,
                                u32 group_resident_count = 0) {
    scratch_stack.clear();
    if (!nodes || !groups || !cluster_meta ||
        (inst_meta.flags & 1u) == 0u ||
        inst_meta.root_node_index == kClusterDagInvalidRef ||
        inst_meta.root_node_index >= node_count) {
        return 0u;
    }

    scratch_stack.push_back(inst_meta.root_node_index);
    u32 nodes_visited = 0u;

    while (!scratch_stack.empty()) {
        const u32 node_idx = scratch_stack.back();
        scratch_stack.resize(scratch_stack.size() - 1u);
        ++nodes_visited;

        const RHIDagHierarchyNode& node = nodes[node_idx];
        for (u32 k = 0; k < kClusterDagFanout; ++k) {
            const RHIDagHierarchyChild& ch = node.children[k];
            if (ch.child_ref == kClusterDagInvalidRef) continue;

            // 1. Conservative top-down ortho LOD error prune.
            const f32 max_err = ComputeDagOrthoProjectedError(
                ch.max_parent_lod_error, max_scale, world_units_per_texel);
            if (max_err <= texel_error_threshold) continue;

            // 2. Conservative frustum cull against local AABB (transformed by caller).
            if (!aabb_visible(ch.box_center, ch.box_extent)) continue;

            if ((ch.child_ref & 0x80000000u) != 0u) {
                const u32 local_first = ch.child_ref & 0x00FFFFFFu;
                const u32 leaf_count  = (ch.child_ref >> 24u) & 0x7Fu;
                for (u32 i = 0; i < leaf_count; ++i) {
                    const u32 global_cid = inst_meta.cluster_base + local_first + i;
                    if (global_cid >= cluster_count) continue;
                    const RHIDagClusterMeta& cm = cluster_meta[global_cid];
                    const u32 self_gid = inst_meta.group_base + cm.group_id;
                    if (self_gid >= group_count) continue;

                    const bool self_resident = !group_resident || self_gid >= group_resident_count ||
                                               group_resident[self_gid] != 0u;
                    if (!self_resident) continue;
                    const f32 parent_err = ComputeDagOrthoProjectedError(
                        groups[self_gid].simplified_error, max_scale, world_units_per_texel);
                    if (parent_err <= texel_error_threshold) continue;

                    if (cm.refined_group_id != kClusterDagInvalidRef) {
                        const u32 ref_gid = inst_meta.group_base + cm.refined_group_id;
                        if (ref_gid >= group_count) continue;
                        const bool refined_resident = !group_resident || ref_gid >= group_resident_count ||
                                                      group_resident[ref_gid] != 0u;
                        const f32 self_err = ComputeDagOrthoProjectedError(
                            groups[ref_gid].simplified_error, max_scale, world_units_per_texel);
                        if (refined_resident && self_err > texel_error_threshold) continue;
                    }
                    emit_cluster(global_cid);
                }
            } else {
                const u32 child_node = inst_meta.node_base + (ch.child_ref & 0x00FFFFFFu);
                if (child_node < node_count) {
                    scratch_stack.push_back(child_node);
                }
            }
        }
    }
    return nodes_visited;
}

// Conservative perspective projected error (normalized screen-height units,
// compared against pixel_error / viewport_height). Matches
// ContentTools/modules/cluster_dag/ClusterDag.cpp::ComputeProjectedError and
// ClusterDagTraversal.wgsl::compute_projected_error_world.
[[nodiscard]] inline f32 ComputeDagPerspectiveProjectedError(
    const f32 local_center[3], f32 local_radius, f32 local_error,
    const prism::math::m4x4& world_matrix, f32 max_scale,
    const f32 cam_pos[3], f32 proj_y, f32 z_near) noexcept {
    if (local_error >= 1.0e30f) return 1.0e38f;
    if (local_error <= 0.0f || max_scale <= 0.0f) return 0.0f;
    const f32 wx = prism::math::elem(world_matrix, 0, 0) * local_center[0] +
                   prism::math::elem(world_matrix, 1, 0) * local_center[1] +
                   prism::math::elem(world_matrix, 2, 0) * local_center[2] +
                   prism::math::elem(world_matrix, 3, 0);
    const f32 wy = prism::math::elem(world_matrix, 0, 1) * local_center[0] +
                   prism::math::elem(world_matrix, 1, 1) * local_center[1] +
                   prism::math::elem(world_matrix, 2, 1) * local_center[2] +
                   prism::math::elem(world_matrix, 3, 1);
    const f32 wz = prism::math::elem(world_matrix, 0, 2) * local_center[0] +
                   prism::math::elem(world_matrix, 1, 2) * local_center[1] +
                   prism::math::elem(world_matrix, 2, 2) * local_center[2] +
                   prism::math::elem(world_matrix, 3, 2);
    const f32 dx = wx - cam_pos[0];
    const f32 dy = wy - cam_pos[1];
    const f32 dz = wz - cam_pos[2];
    const f32 world_radius = local_radius * max_scale;
    const f32 world_error  = local_error * max_scale;
    const f32 dist = std::sqrt(dx * dx + dy * dy + dz * dz) - world_radius;
    const f32 denom = dist > z_near ? dist : z_near;
    return (world_error / denom) * (proj_y * 0.5f);
}

// Iterative top-down 4-way BVH traversal + exact watertight DAG cut for
// perspective views (point/spot shadow atlas pages). Matches
// ContentTools::cluster_dag::Traverse4WayBvh & ClusterDagTraversal.wgsl.
template <typename AabbVisibleFn, typename EmitClusterFn>
inline u32 TraverseDagBvh4Perspective(const RHIDagHierarchyNode* nodes, u32 node_count,
                                      const RHIDagClusterGroup* groups, u32 group_count,
                                      const RHIDagClusterMeta* cluster_meta, u32 cluster_count,
                                      const RHIDagInstanceMeta& inst_meta,
                                      const prism::math::m4x4& world_matrix,
                                      f32 max_scale,
                                      const f32 cam_pos[3],
                                      f32 proj_y,
                                      f32 z_near,
                                      f32 error_threshold,
                                      utl::vector<u32>& scratch_stack,
                                      AabbVisibleFn&& aabb_visible,
                                      EmitClusterFn&& emit_cluster,
                                      const u32* group_resident = nullptr,
                                      u32 group_resident_count = 0) {
    scratch_stack.clear();
    if (!nodes || !groups || !cluster_meta ||
        (inst_meta.flags & 1u) == 0u ||
        inst_meta.root_node_index == kClusterDagInvalidRef ||
        inst_meta.root_node_index >= node_count) {
        return 0u;
    }

    scratch_stack.push_back(inst_meta.root_node_index);
    u32 nodes_visited = 0u;

    while (!scratch_stack.empty()) {
        const u32 node_idx = scratch_stack.back();
        scratch_stack.resize(scratch_stack.size() - 1u);
        ++nodes_visited;

        const RHIDagHierarchyNode& node = nodes[node_idx];
        for (u32 k = 0; k < kClusterDagFanout; ++k) {
            const RHIDagHierarchyChild& ch = node.children[k];
            if (ch.child_ref == kClusterDagInvalidRef) continue;

            const f32 max_err = ComputeDagPerspectiveProjectedError(
                ch.lod_center, ch.lod_radius, ch.max_parent_lod_error,
                world_matrix, max_scale, cam_pos, proj_y, z_near);
            if (max_err <= error_threshold) continue;

            if (!aabb_visible(ch.box_center, ch.box_extent)) continue;

            if ((ch.child_ref & 0x80000000u) != 0u) {
                const u32 local_first = ch.child_ref & 0x00FFFFFFu;
                const u32 leaf_count  = (ch.child_ref >> 24u) & 0x7Fu;
                for (u32 i = 0; i < leaf_count; ++i) {
                    const u32 global_cid = inst_meta.cluster_base + local_first + i;
                    if (global_cid >= cluster_count) continue;
                    const RHIDagClusterMeta& cm = cluster_meta[global_cid];
                    const u32 self_gid = inst_meta.group_base + cm.group_id;
                    if (self_gid >= group_count) continue;

                    const RHIDagClusterGroup& self_g = groups[self_gid];
                    const bool self_resident = !group_resident || self_gid >= group_resident_count ||
                                               group_resident[self_gid] != 0u;
                    if (!self_resident) continue;
                    const f32 parent_err = ComputeDagPerspectiveProjectedError(
                        self_g.lod_center, self_g.lod_radius, self_g.simplified_error,
                        world_matrix, max_scale, cam_pos, proj_y, z_near);
                    if (parent_err <= error_threshold) continue;

                    if (cm.refined_group_id != kClusterDagInvalidRef) {
                        const u32 ref_gid = inst_meta.group_base + cm.refined_group_id;
                        if (ref_gid >= group_count) continue;
                        const bool refined_resident = !group_resident || ref_gid >= group_resident_count ||
                                                      group_resident[ref_gid] != 0u;
                        const RHIDagClusterGroup& ref_g = groups[ref_gid];
                        const f32 self_err = ComputeDagPerspectiveProjectedError(
                            ref_g.lod_center, ref_g.lod_radius, ref_g.simplified_error,
                            world_matrix, max_scale, cam_pos, proj_y, z_near);
                        if (refined_resident && self_err > error_threshold) continue;
                    }
                    emit_cluster(global_cid);
                }
            } else {
                const u32 child_node = inst_meta.node_base + (ch.child_ref & 0x00FFFFFFu);
                if (child_node < node_count) {
                    scratch_stack.push_back(child_node);
                }
            }
        }
    }
    return nodes_visited;
}

} // namespace prism::graphics::rhi

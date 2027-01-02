#pragma once
#include "BVH.hpp"
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include <functional>
#include <span>
#include <memory>
#include <vector>

namespace prism::animation { class PoseDigestTable; }
namespace prism::graphics::ray_geometry {
using Node = utl::BVH::PackedNode;
using Triangle = utl::BVH::PackedTriangle;
struct MeshBLAS {
    u64 geometry_digest{};
    prism::utl::vector<Node> nodes;
    prism::utl::vector<Triangle> triangles;
};
// Reject malformed/nonfinite geometry before calling the existing CPU builder.
std::shared_ptr<const MeshBLAS> BuildMeshBLAS(const rhi::RHIMeshAsset& mesh);
// A synchronous range runner lets offline callers refit without a job pool.
using PoseParallelFor = void (*)(u32, const std::function<void(u32)>&);
// Preserve primitive IDs and the bind mesh's packed topology. Positions
// are in mesh space, with three tightly packed floats per vertex.
std::shared_ptr<const MeshBLAS> RefitMeshPose(const MeshBLAS& bind, const rhi::RHIMeshAsset& asset,
                                             std::span<const f32> positions, PoseParallelFor run = nullptr);

// Owned by one animated instance. Published poses remain read-only until
// every consumer has released them. Both slots share the same bind topology.
class MeshPoseRefitter {
public:
    enum class DigestSource { Computed, Offline, Recent, Mismatch };
    explicit MeshPoseRefitter(std::shared_ptr<const MeshBLAS> bind,
        std::shared_ptr<const prism::animation::PoseDigestTable> baked = {})
        : bind_(std::move(bind)), baked_(std::move(baked)) {}
    DigestSource LastDigestSource() const { return source_; }
    // Optional exact input to CPU skinning. Only supply this for a fixed
    // bind asset and skeleton. Arbitrary position streams always hash in full.
    std::shared_ptr<const MeshBLAS> Refit(const rhi::RHIMeshAsset& asset,
                                         std::span<const f32> positions, PoseParallelFor run = nullptr,
                                         std::span<const f32> skinMatrices = {}, bool verify = false);
private:
    std::shared_ptr<const MeshBLAS> bind_;
    std::shared_ptr<MeshBLAS> slots_[2];
    struct PoseDigest { std::vector<f32> matrices; u64 digest; };
    std::shared_ptr<const prism::animation::PoseDigestTable> baked_;
    DigestSource source_{};
    bool checked_bake_{};
    std::vector<PoseDigest> recent_;
    size_t next_{};
};

struct InstanceInput {
    std::shared_ptr<const MeshBLAS> mesh;
    math::m4x4 world;
    u32 instance_id;
    // Posed instances use the immutable bind mesh for topology identity and
    // a private, refitted copy for the current pose.
    std::shared_ptr<const MeshBLAS> bind_mesh{};
};
struct Instance {
    float inverse_rows[3][4]{};
    u32 root{}, instance_id{}, pad[2]{};
};
static_assert(sizeof(Instance)==64);
struct SceneBVH {
    std::vector<Node> top, bottom;
    std::vector<Triangle> triangles;
    std::vector<Instance> instances;
    // Complete scene or failure: incomplete geometry must never certify sky.
    bool Build(std::span<const InstanceInput> inputs);
    // Refit keeps the first moving pose's leaf order while immutable BLAS
    // identities and input order match. Full builds remain the reference.
    bool BuildMoving(std::span<const InstanceInput> inputs, bool& reusedMeshes, bool allowRefit = false,
                     PoseParallelFor packPose = nullptr);
    u32 RefittedLeaves() const { return refitted_leaves_; }
    u32 SingleRefittedLeaf() const {
        return refitted_leaves_ == 1 ? leaves_[unchanged_prefix_].node : ~0u;
    }
    // In input order. A new layout invalidates the complete prefix.
    u32 UnchangedPrefix() const { return unchanged_prefix_; }
    // Immutable prefix common to the current and immediately preceding layouts.
    struct PackedPrefix { u32 nodes{}, triangles{}; };
    PackedPrefix RetainedMeshes() const { return retained_meshes_; }
    struct PoseRange {
        u32 root, nodes, first, triangles;
        u64 digest;
    };
    std::span<const PoseRange> PoseRanges() const { return pose_ranges_; }
private:
    struct PackedSource {
        std::weak_ptr<const MeshBLAS> mesh;
        u32 instance, root;
        u32 pose_range{~0u};
    };
    std::vector<PackedSource> sources_;
    PackedPrefix retained_meshes_{};
    std::vector<PoseRange> pose_ranges_;
    struct MotionLeaf {
        math::m4x4 world;
        u32 node;
    };
    std::vector<MotionLeaf> leaves_; // indexed before partitioning, not by entity ID
    std::vector<u32> parents_;
    u32 refitted_leaves_{};
    u32 unchanged_prefix_{};
    void RefitBounds(u32 node, const Node& bounds);
    bool BuildInternal(std::span<const InstanceInput> inputs, bool* reusedMeshes, bool allowRefit,
                       PoseParallelFor packPose);
};
struct Hit {
    float t{}, u{}, v{};
    u32 instance_id{~0u}, triangle_id{~0u};
    bool front_facing{}; // World winding for a scene trace, including mirrored instances.
    u64 geometry_digest{};
};
// Coverage uses the source primitive and barycentrics. Return 1 for a covered
// texel, 0 to continue through a cutout, -1 for unavailable surface data.
using HitCoverage = std::function<int(const Hit&)>;
// 0 = segment miss, 1 = nearest covered two-sided triangle, -1 = unknown.
int Trace(const SceneBVH&, const float origin[3], const float direction[3],
          float tmin, float tmax, Hit&, const HitCoverage& coverage = {});
}

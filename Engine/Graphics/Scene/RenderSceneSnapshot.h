#pragma once

#include "../../Common/PrimitiveTypes.h"
#include "../../Common/Id.h"
#include "../../Utilities/Vector.h"
#include "../RHI/Core/RHITypes.h"
#include "../../EngineAPI/GameEntity.h"
#include <array>
#include <mutex>
#include <optional>
#include <memory>
#include <unordered_map>
#include <span>
#include <vector>

namespace prism::graphics::rhi {
    class RHIDeviceBase;
}

namespace prism::graphics {

class RenderScene;
struct RenderProxy;
namespace ray_geometry { struct MeshBLAS; class MeshPoseRefitter; }

// Sample once per snapshot. Merged drawing and first-hit geometry must use
// the same joint matrices, even when the entity transform does not change.
struct SkinPose {
    id::id_type skeleton{};
    std::vector<f32> matrices;
    std::vector<f32> positions;
    std::shared_ptr<const ray_geometry::MeshBLAS> bind, mesh;
    std::shared_ptr<ray_geometry::MeshPoseRefitter> refitter;
    math::v3 center{}, extent{};
};

// GPU memory layout: 192 bytes total, 16-byte aligned for optimal GPU access
struct InstanceData {
    static constexpr u32 kSkipHZB = 0x2u; // Deforming geometry has no stable depth bounds.

    math::m4x4 world_matrix;              // 64 bytes - offsets 0-63
    math::m4x4 inverse_world_matrix;      // 64 bytes - offsets 64-127
    id::id_type geometry_id;              // 4 bytes - offset 128
    id::id_type material_id;              // 4 bytes - offset 132
    u32 cluster_start;                    // 4 bytes - offset 136
    u32 cluster_count;                    // 4 bytes - offset 140
    u32 cluster_map_base;                 // 4 bytes - offset 144
    u32 meshlet_base{ 0 };                // 4 bytes - offset 148 (meta1.y: base index into global_meshlet_buffer_)
    id::id_type entity_id{id::invalid_id}; // Offset 152; complete ECS identity for emitter ownership.
    u32 source_instance_index{0};         // offset 156, global owner in packed batches
    math::v3 bounds_center;               // 16 bytes - offsets 160-175 (simd::float3 is 16 B on arm64; lane 4 = padding)
    alignas(16) f32 bounds_radius;        // 4 bytes - offset 176 (verified via offsetof; all shader mirrors must read @176)
    u32 culling_flags{0};                 // offset 180, bit 1 skips HZB
    u32 bounds_padding;                   // 4 bytes - offset 184-187
    u32 bounds_padding2;                  // 4 bytes - offset 188-191 (total 192 bytes)
    // Geometry handles (including individual views of a multi-primitive asset)
    // and RHI mesh slots have separate lifetimes and numbering.
    id::id_type ResolveRHIMeshId() const;
};

static_assert(offsetof(InstanceData, meshlet_base) == 148 && offsetof(InstanceData, source_instance_index) == 156 &&
              offsetof(InstanceData, bounds_radius) == 176 && offsetof(InstanceData, culling_flags) == 180);
static_assert(sizeof(InstanceData) == 192, "InstanceData must be 192 bytes for GPU alignment");

struct ClusterRef {
    id::id_type geometry_id;              // 4 bytes
    u32 cluster_index;                    // 4 bytes
    u32 meshlet_id;                       // 4 bytes - NEW: index into global meshlet array
    u32 padding;                          // 4 bytes - maintain 16-byte alignment
};

static_assert(sizeof(ClusterRef) == 16, "ClusterRef must be 16 bytes for GPU alignment");

class RenderSceneSnapshot {
public:
    RenderSceneSnapshot() = default;
    ~RenderSceneSnapshot() = default;
    
    RenderSceneSnapshot(const RenderSceneSnapshot&) = delete;
    RenderSceneSnapshot& operator=(const RenderSceneSnapshot&) = delete;
    
    bool Initialize(rhi::RHIDeviceBase* device, 
                    u32 initial_instance_capacity = 1000,
                    u32 initial_cluster_capacity = 10000);
    
    void Shutdown();

    // Warm a tail of identical, untextured draw slots without creating scene
    // entities. Culling and drawing use the resident layout. World queries
    // use only the live prefix, whose order and cluster IDs are unchanged.
    void ReserveTransientMesh(id::id_type geometry, u32 slots);
    std::span<const InstanceData> ActiveInstances() const {
        return {instance_data_cpu_.data(), active_instance_count_};
    }
    // ActiveInstances excludes empty padding. A woken transient still draws,
    // but also needs exclusion from static bounds and placement.
    bool IsTransientInstance(size_t index) const {
        return transient_slots_ && index < active_instance_count_ &&
               instance_count_ - index <= transient_slots_ &&
               instance_data_cpu_[index].geometry_id == transient_geometry_ &&
               !instance_data_cpu_[index].material_id;
    }
    u32 ActiveClusterCount() const { return active_cluster_count_; }
    u64 ActiveGeometrySignature() const { return active_signature_; }
    
    // Pin extraction to the revision used for lighting invalidation, when supplied.
    // Supplying missingGeometry requires a complete snapshot. Report the number
    // of unresolved proxies and leave the previous staging data intact on a miss.
    bool Rebind(const RenderScene& scene, std::optional<u64> expectedRevision = std::nullopt,
                u32* missingGeometry = nullptr);
    bool PartialUpdate(const RenderScene& scene, const utl::vector<game_entity::entity_id>& dirty_entities);
    // The world pipeline samples a revision, not an ECS dirty list. Extract
    // changed rows from that exact revision or rebind if the layout changed.
    bool RefreshTransforms(const RenderScene& scene, u64 expectedRevision, u32* missingGeometry = nullptr);
    bool PollSkinning(bool enabled);
    const SkinPose* GetSkinPose(id::id_type entity) const { return FindPose(poses_, entity); }
    u64 LayoutRevision() const { return layout_revision_; }
    u64 PoseRevision() const { return pose_revision_; }
    struct InstanceRange { u32 first, count; };
    // Activation of a preallocated draw row still changes GI membership.
    // Only the two resident draw buffers may use those ranges, since a row
    // on deactivation can lie outside the new ActiveInstances() span.
    bool CanPatchDrawInstances() const { return motion_upload_; }
    std::span<const InstanceRange> DrawChanges() const { return changed_instances_; }
    std::span<const InstanceRange> ChangedInstances() const {
        return last_update_was_partial_ ? DrawChanges() : std::span<const InstanceRange>{};
    }
    static bool TransientUpdatesEnabled();
    // An incremental consumer needs both footprints, including the one vacated.
    std::span<const InstanceData> PreviousTransforms(const std::array<u64, 4>& pose) const {
        if (!motion_upload_ || !last_update_was_partial_ || full_copy_pending_ ||
            changed_instances_.empty() || pose != previous_pose_) return {};
        return {previous_transforms_.data(), static_cast<std::size_t>(previous_transforms_.size())};
    }
    void ResolveUpload(bool submitted);
    
    rhi::ResourceHandle GetInstanceBuffer() const { return instance_buffer_; }
    rhi::ResourceHandle GetClusterRefBuffer() const { return cluster_ref_buffer_; }
    u32 GetInstanceCount() const { return instance_count_; }
    u32 GetClusterRefCount() const { return cluster_ref_count_; }
    u64 GetGeometrySignature() const { return geometry_signature_; }
    // Per-owner revisions and local extents use ActiveInstances() indices.
    u64 GeometryRevision(u32 instance) const { return geometry_revisions_[instance]; }
    // A transform-only edit can keep the mesh map while changing occluder depth.
    std::array<u64, 4> GetDepthIdentity() const {
        return {source_scene_id_, source_revision_, resource_epoch_, geometry_signature_ ^ pose_revision_};
    }
    // A pending one-cluster placeholder must not qualify as real draw data.
    bool HasPendingGeometry() const { return pending_geometry_count_ != 0; }
    bool LastUpdateWasPartial() const { return last_update_was_partial_; }
    bool NeedsFullRebuild() const { return needs_full_rebuild_; }
    // For consumers without a dirty list, compare against the last published extraction.
    bool NeedsFullRebuild(const RenderScene& scene, u64 revision) const;
    void ClearFullRebuildFlag() { needs_full_rebuild_ = false; }
    // A14: external trigger so per-frame watchers can force a re-extract
    // (e.g. entities spawned after the first frame previously stayed
    // invisible because the flag was only set on Initialize/capacity growth).
    void MarkFullRebuild() { needs_full_rebuild_ = true; }
    
    const utl::vector<InstanceData>& GetInstanceData() const { return instance_data_cpu_; }
    // Parallel CPU-only local AABB half-extents (negative sentinel when unresolved)
    // so shadow cascade fitting can project the exact affine box along lightDir.
    const utl::vector<math::v3>& GetInstanceLocalExtents() const { return instance_local_extents_cpu_; }

    // Tight vertex box for static probe placement. The center is transformed
    // once here, while the local half-extents are projected by abs(M) at fit time.
    bool GetInstanceGeometryBounds(u32 index, math::v3& worldCenter, math::v3& localExtent) const;

    // Upload staging data to GPU buffers (requires command buffer for GPU->GPU copy)
    bool UploadToGPUBuffers(rhi::RHICommandBuffer* cmd_buffer);

private:
    rhi::RHIDeviceBase* device_{ nullptr };
    
    rhi::ResourceHandle instance_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle cluster_ref_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle instance_staging_buffer_{ rhi::handles::INVALID_RESOURCE };
    rhi::ResourceHandle cluster_ref_staging_buffer_{ rhi::handles::INVALID_RESOURCE };
    
    utl::vector<InstanceData> instance_data_cpu_;
    utl::vector<math::v3> instance_local_extents_cpu_;
    utl::vector<u64> geometry_revisions_;
    
    u32 instance_count_{ 0 };
    u32 cluster_ref_count_{ 0 };
    u32 active_instance_count_{}, active_cluster_count_{};
    u64 active_signature_{};
    id::id_type transient_geometry_{id::invalid_id};
    u32 transient_slots_{};
    u32 instance_capacity_{ 0 };
    u32 cluster_ref_capacity_{ 0 };
    u64 geometry_signature_{ 0 };
    u64 source_scene_id_{};
    u64 source_revision_{};
    u64 layout_revision_{};
    u64 resource_epoch_{};
    u64 pose_revision_{};
    bool track_skinning_{};
    using PoseMap = std::unordered_map<id::id_type, std::shared_ptr<const SkinPose>>;
    PoseMap poses_, sampled_poses_;
    static const SkinPose* FindPose(const PoseMap& poses, id::id_type entity) {
        const auto it = poses.find(entity);
        return it == poses.end() ? nullptr : it->second.get();
    }
    bool SampleSkinning(std::span<const InstanceData> instances);
    void PublishSkinning();
    u32 pending_geometry_count_{};
    bool last_update_was_partial_{};
    std::vector<InstanceRange> changed_instances_;
    std::array<u64, 4> previous_pose_{};
    utl::vector<InstanceData> previous_transforms_;
    bool full_copy_pending_{true};
    bool copy_recorded_{};
    bool motion_upload_{};
    
    bool needs_full_rebuild_{ true };
    bool initialized_{ false };
    std::recursive_mutex mutex_;
    
    bool AllocateBuffers(u32 instance_capacity, u32 cluster_capacity);
    bool ResizeBuffersIfNeeded(u32 required_instances, u32 required_cluster_refs);
    bool UploadInstanceData(const InstanceData* data, u32 count, u64 first_instance = 0);
    bool UploadClusterRefs(const ClusterRef* refs, u32 count);
    bool UpdateInstances(const RenderScene& scene, const utl::vector<game_entity::entity_id>& dirty,
                         std::optional<u64> expectedRevision, u32* missingGeometry = nullptr);
    bool ExtractSceneData(std::span<const RenderProxy> proxies,
                         utl::vector<InstanceData>& out_instances,
                         utl::vector<math::v3>& out_local_extents,
                         utl::vector<u64>& out_revisions,
                         utl::vector<ClusterRef>& out_cluster_refs,
                         u64& out_geometry_signature,
                         u32& out_pending_geometry_count, bool requireComplete);
};

} // namespace prism::graphics

#include "RenderSceneSnapshot.h"
#include "../RenderScene.h"
#include "../RenderMesh.h"
#include "../Utilities/GeometryFirstHit.h"
#include "../Utilities/CPUStallAudit.h"
#include "../RenderPipeline/Modules/SCProbeBatchGroup.h"
#include "../../Components/AnimationPlayer.h"
#include "../../Animation/AnimationRuntime.h"
#include "../../JobSystem/JobSystem.h"
#include "../RenderProxy.h"
#include "../../Components/Cluster.h"
#include "../../Graphics/Nanite/NaniteResourceManager.h"
#include "../../Graphics/RHI/Core/RHIDevice.h"
#include "../../Graphics/RHI/Core/RHICommand.h"
#include "../../Graphics/RHI/Core/RHIGpuMesh.h"
#include "../../Graphics/RHI/Core/RHIMath.h"
#include "../../Content/ContentToEngine.h"
#include <iostream>
#include <cmath>
#include <ctime>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>
#include <optional>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics {

id::id_type InstanceData::ResolveRHIMeshId() const {
    return content::get_rhi_mesh_id(geometry_id);
}

namespace {
void AppendGeometrySignature(u64& signature, const InstanceData& instance,
                             const std::optional<nanite::NaniteResourceManager::GeometryView>& resource) {
    const u64 revision = resource ? resource->revision : 0;
    signature = (signature ^ (u64(instance.geometry_id) * 0x9E3779B97F4A7C15ull +
                              u64(instance.cluster_count))) * 1099511628211ull;
    signature = (signature ^ instance.material_id) * 1099511628211ull;
    signature = (signature ^ revision) * 1099511628211ull;
    // A CPU mesh can acquire its GPU association without a new asset
    // revision. Its cluster references then stop using the fallback ID 0.
    if (resource && resource->gpu_mesh && instance.cluster_count > 1)
        signature = (signature ^ resource->gpu_mesh->GetMeshletCount()) * 1099511628211ull;
}

void AppendClusterRefs(utl::vector<ClusterRef>& refs, const InstanceData& instance,
                       const nanite::NaniteResourceManager::GeometryView& mesh) {
    for (u32 i = 0; i < instance.cluster_count; ++i) {
        const u32 local = mesh.gpu_mesh && i < mesh.gpu_mesh->GetMeshletCount() ? i : 0;
        refs.push_back({instance.geometry_id, instance.cluster_start + i, local, 0});
    }
}

void UpdateBounds(InstanceData& instance, const math::v3& center, const math::v3& extent) {
    instance.bounds_center = rhi::math::TransformPoint(instance.world_matrix, center);
    // Opposite corners have the same distance from the transformed center.
    // Four half-diagonals give the tight enclosing radius of the affine box,
    // including shear and reflection, without inflating rotated rigid meshes.
    const auto x = math::xyz(math::column(instance.world_matrix, 0)) * extent.x;
    const auto y = math::xyz(math::column(instance.world_matrix, 1)) * extent.y;
    const auto z = math::xyz(math::column(instance.world_matrix, 2)) * extent.z;
    instance.bounds_radius = std::sqrt(std::max({
        rhi::math::LengthSquared(x + y + z), rhi::math::LengthSquared(x + y - z),
        rhi::math::LengthSquared(x - y + z), rhi::math::LengthSquared(x - y - z)}));
}

void UpdateInstanceTransformAndBounds(InstanceData& instance,
                                      const RenderProxy& proxy,
                                      const std::optional<nanite::NaniteResourceManager::GeometryView>& resource,
                                      const SkinPose* pose = nullptr) {
    instance.world_matrix = proxy.transform;
    instance.inverse_world_matrix = rhi::math::Inverse(proxy.transform);
    if (!resource || !resource->asset_resolved) {
        instance.bounds_center = math::xyz(math::column(proxy.transform, 3));
        instance.bounds_radius = 1.f;
        return;
    }

    if (pose) UpdateBounds(instance, pose->center, pose->extent);
    else UpdateBounds(instance, resource->local_bounds.center, resource->local_bounds.extent);
}
} // anonymous namespace

bool RenderSceneSnapshot::GetInstanceGeometryBounds(u32 index, math::v3& worldCenter, math::v3& localExtent) const {
    if (index >= active_instance_count_) return false;
    const auto& instance = instance_data_cpu_[index];
    const auto bounds = nanite::NaniteResourceManager::Get().GetVertexBounds(instance.geometry_id, GeometryRevision(index));
    if (!bounds) return false;
    worldCenter = rhi::math::TransformPoint(instance.world_matrix, bounds->center);
    localExtent = bounds->extent;
    return true;
}

bool RenderSceneSnapshot::Initialize(rhi::RHIDeviceBase* device,
                                     u32 initial_instance_capacity,
                                     u32 initial_cluster_capacity) {
    if (!device || initialized_) {
        return false;
    }
    
    device_ = device;
    
    if (!AllocateBuffers(initial_instance_capacity, initial_cluster_capacity)) {
        return false;
    }
    
    initialized_ = true;
    needs_full_rebuild_ = true;
    
    return true;
}

void RenderSceneSnapshot::Shutdown() {
    if (!initialized_) {
        return;
    }
    
    if (instance_buffer_ != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(instance_buffer_);
        instance_buffer_ = rhi::handles::INVALID_RESOURCE;
    }
    
    if (cluster_ref_buffer_ != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(cluster_ref_buffer_);
        cluster_ref_buffer_ = rhi::handles::INVALID_RESOURCE;
    }
    
    if (instance_staging_buffer_ != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(instance_staging_buffer_);
        instance_staging_buffer_ = rhi::handles::INVALID_RESOURCE;
    }
    
    if (cluster_ref_staging_buffer_ != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(cluster_ref_staging_buffer_);
        cluster_ref_staging_buffer_ = rhi::handles::INVALID_RESOURCE;
    }
    
    instance_count_ = 0;
    cluster_ref_count_ = 0;
    ReserveTransientMesh(id::invalid_id, 0);
    active_instance_count_ = active_cluster_count_ = 0;
    active_signature_ = 0;
    instance_capacity_ = 0;
    cluster_ref_capacity_ = 0;
    geometry_signature_ = 0;
    source_scene_id_ = 0;
    source_revision_ = 0;
    resource_epoch_ = 0;
    pending_geometry_count_ = 0;
    poses_.clear();
    sampled_poses_.clear();
    pose_revision_ = 0;
    track_skinning_ = false;
    last_update_was_partial_ = false;
    changed_instances_.clear();
    motion_upload_ = copy_recorded_ = false;
    full_copy_pending_ = true;
    instance_data_cpu_.clear();
    instance_local_extents_cpu_.clear();
    geometry_revisions_.clear();
    initialized_ = false;
}

bool RenderSceneSnapshot::AllocateBuffers(u32 instance_capacity, u32 cluster_capacity) {
    const u64 instance_buffer_size = instance_capacity * sizeof(InstanceData);
    const u64 cluster_buffer_size = cluster_capacity * sizeof(ClusterRef);
    
    rhi::BufferDesc instance_desc{};
    instance_desc.size = instance_buffer_size;
    instance_desc.type = rhi::BufferType::Structured;
    instance_desc.usage = rhi::GPUMemoryUsage::Static;
    instance_desc.structured.elementCount = instance_capacity;
    instance_desc.structured.elementStride = sizeof(InstanceData);
    instance_desc.name = "SceneSnapshot_InstanceBuffer";

    // std::cout << "[RenderSceneSnapshot] Creating instance buffer: capacity=" << instance_capacity
    //           << " size=" << instance_buffer_size << " bytes" << std::endl;

    instance_buffer_ = device_->CreateBuffer(instance_desc);
    if (instance_buffer_ == rhi::handles::INVALID_RESOURCE) {
        return false;
    }
    
    rhi::BufferDesc cluster_desc{};
    cluster_desc.size = cluster_buffer_size;
    cluster_desc.type = rhi::BufferType::Structured;
    cluster_desc.usage = rhi::GPUMemoryUsage::Static;
    cluster_desc.structured.elementCount = cluster_capacity;
    cluster_desc.structured.elementStride = sizeof(ClusterRef);
    cluster_desc.name = "SceneSnapshot_ClusterRefBuffer";
    
    cluster_ref_buffer_ = device_->CreateBuffer(cluster_desc);
    if (cluster_ref_buffer_ == rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(instance_buffer_);
        instance_buffer_ = rhi::handles::INVALID_RESOURCE;
        return false;
    }
    
    rhi::BufferDesc instance_staging_desc{};
    instance_staging_desc.size = instance_buffer_size;
    instance_staging_desc.type = rhi::BufferType::Raw;
    instance_staging_desc.usage = rhi::GPUMemoryUsage::Staging;
    instance_staging_desc.name = "SceneSnapshot_InstanceStagingBuffer";
    
    instance_staging_buffer_ = device_->CreateBuffer(instance_staging_desc);
    if (instance_staging_buffer_ == rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(instance_buffer_);
        device_->DestroyBuffer(cluster_ref_buffer_);
        instance_buffer_ = rhi::handles::INVALID_RESOURCE;
        cluster_ref_buffer_ = rhi::handles::INVALID_RESOURCE;
        return false;
    }
    
    rhi::BufferDesc cluster_staging_desc{};
    cluster_staging_desc.size = cluster_buffer_size;
    cluster_staging_desc.type = rhi::BufferType::Raw;
    cluster_staging_desc.usage = rhi::GPUMemoryUsage::Staging;
    cluster_staging_desc.name = "SceneSnapshot_ClusterRefStagingBuffer";
    
    cluster_ref_staging_buffer_ = device_->CreateBuffer(cluster_staging_desc);
    if (cluster_ref_staging_buffer_ == rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(instance_buffer_);
        device_->DestroyBuffer(cluster_ref_buffer_);
        device_->DestroyBuffer(instance_staging_buffer_);
        instance_buffer_ = rhi::handles::INVALID_RESOURCE;
        cluster_ref_buffer_ = rhi::handles::INVALID_RESOURCE;
        instance_staging_buffer_ = rhi::handles::INVALID_RESOURCE;
        return false;
    }
    
    instance_capacity_ = instance_capacity;
    cluster_ref_capacity_ = cluster_capacity;
    
    return true;
}

bool RenderSceneSnapshot::ResizeBuffersIfNeeded(u32 required_instances, u32 required_cluster_refs) {
    bool needs_resize = false;
    u32 new_instance_capacity = instance_capacity_;
    u32 new_cluster_capacity = cluster_ref_capacity_;
    
    if (required_instances > instance_capacity_) {
        new_instance_capacity = std::max(required_instances, instance_capacity_ * 2);
        needs_resize = true;
    }
    
    if (required_cluster_refs > cluster_ref_capacity_) {
        new_cluster_capacity = std::max(required_cluster_refs, cluster_ref_capacity_ * 2);
        needs_resize = true;
    }
    
    if (needs_resize) {
        if (instance_buffer_ != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(instance_buffer_);
            instance_buffer_ = rhi::handles::INVALID_RESOURCE;
        }
        if (cluster_ref_buffer_ != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(cluster_ref_buffer_);
            cluster_ref_buffer_ = rhi::handles::INVALID_RESOURCE;
        }
        if (instance_staging_buffer_ != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(instance_staging_buffer_);
            instance_staging_buffer_ = rhi::handles::INVALID_RESOURCE;
        }
        if (cluster_ref_staging_buffer_ != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(cluster_ref_staging_buffer_);
            cluster_ref_staging_buffer_ = rhi::handles::INVALID_RESOURCE;
        }
        
        if (!AllocateBuffers(new_instance_capacity, new_cluster_capacity)) {
            return false;
        }
        
        needs_full_rebuild_ = true;
    }
    
    return true;
}

bool RenderSceneSnapshot::PollSkinning(bool enabled) {
    track_skinning_ = enabled;
    if (!SampleSkinning(ActiveInstances()) ||
        poses_.size() != sampled_poses_.size() ||
        std::any_of(poses_.begin(), poses_.end(), [this](const auto& p) { return !sampled_poses_.contains(p.first); })) {
        // Entering or leaving skinning changes the private vertex ranges.
        MarkFullRebuild();
        return true;
    }
    return poses_ != sampled_poses_;
}

namespace {
using PoseClock = cpu_stall_audit::Clock;
// Same optional per-thread CPU clock as RenderGraphCpuTiming. Never use
// process CPU time as a substitute on platforms without this clock.
std::int64_t PoseThreadTime() {
#if defined(CLOCK_THREAD_CPUTIME_ID) && !defined(_WIN32)
    timespec now{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) == 0)
        return static_cast<std::int64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
#endif
    return -1;
}

struct PoseRangeSample {
    PoseClock::time_point start, end;
    std::int64_t cpuNs = -1;
    bool caller;
};

// Timestamps are private to each range. Publish the aggregate from the render
// thread only after the last writer, never from the worker's audit context.
void ReportPoseRanges(const char* stage, const std::vector<PoseRangeSample>& samples,
                      PoseClock::time_point begin, PoseClock::time_point submitted,
                      PoseClock::time_point wait, PoseClock::time_point done) {
    const auto record = [&](const char* metric, PoseClock::duration value,
                            cpu_stall_audit::Group group = cpu_stall_audit::Group::Individual) {
        char label[64];
        std::snprintf(label, sizeof(label), "%s.%s", stage, metric);
        cpu_stall_audit::Add(label, std::chrono::duration<double, std::milli>(value).count(), group);
    };
    auto first = done, worker = done, lastBegin = begin;
    auto caller = PoseClock::duration::zero();
    const auto* last = &samples.front();
    const auto* longest = last;
    std::int64_t totalNs = 0;
    for (const auto& s : samples) {
        const auto work = s.end - s.start;
        first = std::min(first, s.start);
        lastBegin = std::max(lastBegin, s.start);
        if (s.end > last->end) last = &s;
        if (s.caller) caller += work;
        else worker = std::min(worker, s.start);
        if (work > longest->end - longest->start) longest = &s;
        if (s.cpuNs < 0) totalNs = -1;
        else if (totalNs >= 0) totalNs += s.cpuNs;
        record("total_work", work, cpu_stall_audit::Group::Adjacent);
    }
    // Wait includes the time of outstanding ranges. Only tail measures
    // latency after the final range finished. Work may overlap submission.
    record("submit", submitted - begin);
    record("wait", done - wait);
    record("first", first - begin);
    if (worker != done) record("workers_first", worker - begin);
    record("last_begin", lastBegin - begin);
    record("last_start", last->start - begin);
    record("last_work", last->end - last->start);
    record("tail", done - last->end);
    record("longest", longest->end - longest->start);
    record("caller_work", caller);
    if (totalNs >= 0) {
        const auto cpu = [&](const char* metric, std::int64_t ns) {
            record(metric, std::chrono::duration_cast<PoseClock::duration>(std::chrono::nanoseconds(ns)));
        };
        cpu("last_cpu", last->cpuNs);
        cpu("longest_cpu", longest->cpuNs);
        cpu("total_cpu", totalNs);
    }
}

template<bool Skin>
void RunPoseRanges(u32 count, const std::function<void(u32)>& task) {
    using jobsystem::JobSystem;
    if (!count) return;
    static const bool cooperative = [] {
        const auto* flag = std::getenv("PRIMAL_POSE_COOPERATIVE");
        return !flag || std::strcmp(flag, "0") != 0;
    }();
    const bool audit = cpu_stall_audit::Timing() && cpu_stall_audit::state.active;
    std::vector<PoseRangeSample> samples(audit ? count : 0);
    const auto caller = std::this_thread::get_id();
    const auto run = [&](u32 i) {
        if (!audit) return task(i);
        auto& s = samples[i];
        s.caller = std::this_thread::get_id() == caller;
        s.start = PoseClock::now();
        const auto cpuBegin = PoseThreadTime();
        task(i);
        const auto cpuEnd = PoseThreadTime();
        s.end = PoseClock::now();
        if (cpuBegin >= 0 && cpuEnd >= cpuBegin) s.cpuNs = cpuEnd - cpuBegin;
    };
    const auto begin = audit ? PoseClock::now() : PoseClock::time_point{};
    auto submitted = begin, wait = begin;
    // Skin vertices and BLAS leaves form independent synchronous batches.
    // Queued helpers may outlive the frame, but once Finish returns the cursor
    // is exhausted and the group no longer references the pose or samples.
    static thread_local std::weak_ptr<SCProbeBatchGroup> previous;
    std::shared_ptr<SCProbeBatchGroup> group;
    jobsystem::JobHandle jobs;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
        group = std::make_shared<SCProbeBatchGroup>(count, run);
        if (!cooperative) {
            jobs = JobSystem::ParallelFor(count, [group](u32) { group->DrainOne(); });
        } else if (count > 1 && previous.expired()) {
            previous = group;
            JobSystem::ParallelFor(std::min(count - 1, JobSystem::GetWorkerCount()),
                [group](u32) { group->Drain(); });
        }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (...) {
        // Publication can throw after some helpers started. Finish joins
        // claimed work and completes all unclaimed ranges before any retry.
    }
#endif
    if (audit) submitted = PoseClock::now();
    if (cooperative && group) group->Drain();
    if (audit) wait = PoseClock::now();
    if (!cooperative && jobs.IsValid()) JobSystem::Wait(jobs);
    const bool success = group && group->Finish();
    if (!success) {
        // Retain the original serial retry from immutable bind data.
        cpu_stall_audit::Scope retry("pose.retry");
        for (u32 i = 0; i < count; ++i) task(i);
    } else if (audit) {
        ReportPoseRanges(Skin ? "pose.skin" : "pose.leaves", samples,
                         begin, submitted, wait, PoseClock::now());
    }
}
} // namespace

bool RenderSceneSnapshot::SampleSkinning(std::span<const InstanceData> instances) {
    // A layout rebind can follow a poll in the same frame.
    PoseMap pending;
    pending.swap(sampled_poses_);
    if (!track_skinning_ || !animation_player::any()) return true;
    const bool timing = cpu_stall_audit::Timing() && cpu_stall_audit::state.active;
    auto evalTime = PoseClock::duration::zero();
    // Copy out the player cache before evaluating another animation source.
    // Two instances may reference one clip yet have different poses.
    for (const auto& instance : instances) {
        auto* mesh = RenderMesh::GetByEntityId(instance.entity_id);
        if (!mesh) continue;
        id::id_type skeletonId{};
        const auto start = timing ? PoseClock::now() : PoseClock::time_point{};
        const auto matrices = mesh->EvaluateSkinning(skeletonId);
        if (timing) evalTime += PoseClock::now() - start;
        if (matrices.empty()) continue;
        const auto meshId = instance.ResolveRHIMeshId();
        const auto bind = content::get_rhi_mesh_blas(meshId);
        if (!bind) return false;
        const auto reuse = [&](const PoseMap& source) {
            auto old = source.find(instance.entity_id);
            if (old == source.end() || old->second->bind != bind || old->second->skeleton != skeletonId ||
                !std::equal(matrices.begin(), matrices.end(), old->second->matrices.begin(), old->second->matrices.end()))
                return false;
            sampled_poses_.emplace(instance.entity_id, old->second);
            return true;
        };
        if (reuse(pending) || reuse(poses_)) continue;
        const auto asset = content::acquire_rhi_mesh_asset(meshId);
        const auto* skeleton = prism::animation::get_skeleton(skeletonId);
        if (!asset || !skeleton || !prism::animation::skin_matches_mesh(*skeleton, asset->num_vertices)) return false;
        auto pose = std::make_shared<SkinPose>();
        pose->bind = bind;
        pose->skeleton = skeletonId;
        pose->matrices.assign(matrices.begin(), matrices.end());
        auto& positions = pose->positions;
        positions.resize(3ull * asset->num_vertices);
        if (asset->position_buffer.size() != positions.size() * sizeof(float)) return false;
        const bool parallel = asset->num_vertices >= 16384 && jobsystem::JobSystem::IsRunning() &&
                              jobsystem::JobSystem::GetWorkerCount() > 1;
        static const bool small = cpu_stall_audit::Flag("PRIMAL_POSE_SMALL_RANGES");
        const u32 block = parallel ? (small ? 4096u : 8192u) : asset->num_vertices;
        const auto skin = [&](u32 i) {
            const u32 first = i * block, count = std::min(block, asset->num_vertices - first);
            auto* dst = positions.data() + 3ull * first;
            std::memcpy(dst, asset->position_buffer.data() + 3ull * first * sizeof(f32), 3ull * count * sizeof(f32));
            prism::animation::skin_vertices_cpu(*skeleton, skeleton->skin.data() + first, dst,
                count, pose->matrices.data(), dst, nullptr);
        };
        {
            cpu_stall_audit::Scope phase("pose.skin");
            if (parallel) RunPoseRanges<true>(1 + (asset->num_vertices - 1) / block, skin);
            else skin(0);
        }
        const auto* current = GetSkinPose(instance.entity_id);
        // Bind geometry and the registered skeleton are immutable. Under those
        // identities the same matrix bytes produce the same position stream.
        const bool cacheDigest = parallel && device_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan;
        using Refitter = ray_geometry::MeshPoseRefitter;
        pose->refitter = current && current->bind == bind && current->skeleton == skeletonId ? current->refitter
            : std::make_shared<Refitter>(bind, cacheDigest ? prism::animation::get_pose_digests(skeletonId) : nullptr);
        static const bool audit = cpu_stall_audit::Flag("PRIMAL_POSE_DIGEST_AUDIT");
        static const bool verify = cpu_stall_audit::Flag("PRIMAL_POSE_DIGEST_VERIFY");
        {
            cpu_stall_audit::Scope phase("pose.refit");
            pose->mesh = pose->refitter->Refit(*asset, positions, parallel ? RunPoseRanges<false> : nullptr,
                cacheDigest ? std::span<const f32>(pose->matrices) : std::span<const f32>{}, verify);
        }
        if (!pose->mesh) return false;
        const auto source = pose->refitter->LastDigestSource();
        if (source == Refitter::DigestSource::Mismatch)
            PRIMAL_LOG_STREAM(Error, "Render") << "[PoseDigest] mismatch, discarded cached digests";
        if (audit || verify) {
            const char* kind = source == Refitter::DigestSource::Offline ? "offline" :
                               source == Refitter::DigestSource::Recent ? "recent" : "computed";
            PRIMAL_LOG_STREAM(Info, "Render") << "[PoseDigest] frame="
                << (cpu_stall_audit::state.active ? cpu_stall_audit::state.frame + 1 : 0)
                << " entity=" << instance.entity_id << " source=" << kind << " verify=" << int(verify)
                << " digest=" << pose->mesh->geometry_digest;
        }
        const auto& root = pose->mesh->nodes[0];
        const math::v3 low{root.lo[0], root.lo[1], root.lo[2]};
        const math::v3 high{root.hi[0], root.hi[1], root.hi[2]};
        pose->center = (low + high) * .5f;
        pose->extent = (high - low) * .5f;
        sampled_poses_.emplace(instance.entity_id, std::move(pose));
    }
    if (timing) cpu_stall_audit::Add("pose.evaluate", std::chrono::duration<double, std::milli>(evalTime).count());
    return true;
}

void RenderSceneSnapshot::PublishSkinning() {
    if (poses_ != sampled_poses_) {
        ++pose_revision_;
        poses_.swap(sampled_poses_);
    }
    sampled_poses_.clear();
}

bool RenderSceneSnapshot::NeedsFullRebuild(const RenderScene& scene, u64 revision) const {
    auto& resources = nanite::NaniteResourceManager::Get();
    if (needs_full_rebuild_ || source_scene_id_ != scene.SceneIdentity() ||
        source_revision_ != revision || resource_epoch_ != resources.ResourceEpoch())
        return true;
    // An unresolved placeholder can have the same cluster count as the
    // eventual mesh. Only retry extraction when an asset actually arrived.
    if (HasPendingGeometry()) {
        for (u32 i = 0; i < active_instance_count_; ++i) {
            if (instance_local_extents_cpu_[i].x >= 0) continue;
            const auto mesh = resources.GetOrCreateGeometryView(instance_data_cpu_[i].geometry_id);
            if (mesh && mesh->asset_resolved) return true;
        }
    }
    return false;
}

bool RenderSceneSnapshot::TransientUpdatesEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("PRIMAL_ORB_INCREMENTAL");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void RenderSceneSnapshot::ReserveTransientMesh(id::id_type geometry, u32 slots) {
    if (!slots) geometry = id::invalid_id;
    if (geometry != transient_geometry_) {
        // Hold one reference across the intervals with no live component.
        // The gameplay asset cache outlives this reservation.
        auto& resources = nanite::NaniteResourceManager::Get();
        resources.ReleaseGeometryRef(transient_geometry_);
        resources.AddGeometryRef(geometry);
        transient_geometry_ = geometry;
    }
    transient_slots_ = geometry == id::invalid_id ? 0 : slots;
    MarkFullRebuild();
}

bool RenderSceneSnapshot::Rebind(const RenderScene& scene, std::optional<u64> expectedRevision, u32* missingGeometry) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (missingGeometry) *missingGeometry = 0;
    const auto& resources = nanite::NaniteResourceManager::Get();
    const u64 epoch = resources.ResourceEpoch();
    u64 revision{};
    u64 layoutRevision{};
    const auto proxies = scene.CopyProxies(&revision, &layoutRevision);
    if (expectedRevision && revision != *expectedRevision) return false;

    utl::vector<InstanceData> instances;
    utl::vector<math::v3> local_extents;
    utl::vector<u64> geometry_revisions;
    utl::vector<ClusterRef> cluster_refs;
    u64 geometry_signature = 1469598103934665603ull;
    u32 pendingGeometry = 0;
    if (!ExtractSceneData(proxies, instances, local_extents, geometry_revisions, cluster_refs, geometry_signature,
                          pendingGeometry, missingGeometry != nullptr) || epoch != resources.ResourceEpoch()) {
        return false;
    }
    if (missingGeometry && pendingGeometry) {
        *missingGeometry = pendingGeometry;
        return false;
    }
    if (track_skinning_ && !SampleSkinning({instances.data(), static_cast<std::size_t>(instances.size())})) return false;
    if (!sampled_poses_.empty()) {
        for (u32 i = 0; i < instances.size(); ++i) {
            auto& instance = instances[i];
            if (const auto* pose = FindPose(sampled_poses_, instance.entity_id)) {
                UpdateBounds(instance, pose->center, pose->extent);
                local_extents[i] = pose->extent;
            }
        }
    }

    const auto activeCount = static_cast<u32>(instances.size());
    const auto activeClusters = static_cast<u32>(cluster_refs.size());
    const auto activeSignature = geometry_signature;
    if (transient_slots_ && activeCount && !pendingGeometry) {
        u32 used = 0;
        while (used < activeCount) {
            const auto& tail = instances[activeCount - used - 1];
            if (tail.geometry_id != transient_geometry_ || tail.material_id) break;
            ++used;
        }
        const auto mesh = nanite::NaniteResourceManager::Get().GetOrCreateGeometryView(transient_geometry_);
        const u32 spare = transient_slots_ - std::min(used, transient_slots_);
        // A warm capacity hint cannot consume space needed by real geometry.
        // These are the culling shader's global instance and cluster limits.
        if (mesh && mesh->asset_resolved && mesh->cluster_data.cluster_count &&
            u64(activeCount) + spare <= 100'000 &&
            activeClusters + u64(spare) * mesh->cluster_data.cluster_count <= 1'000'000) {
            if (device_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan && TransientUpdatesEnabled()) {
                local_extents.reserve(activeCount + spare);
                geometry_revisions.reserve(activeCount + spare);
            }
            // A negative radius denotes the empty sphere. Both the view and
            // cascade frustum tests discard it before pulling vertices.
            // Padding never enters pose evaluation, inversion or world bounds.
            for (; used < transient_slots_; ++used) {
                InstanceData slot{};
                slot.bounds_radius = std::numeric_limits<float>::lowest();
                slot.geometry_id = transient_geometry_;
                slot.cluster_map_base = slot.cluster_start = static_cast<u32>(cluster_refs.size());
                slot.cluster_count = mesh->cluster_data.cluster_count;
                AppendClusterRefs(cluster_refs, slot, *mesh);
                instances.push_back(slot);
                AppendGeometrySignature(geometry_signature, slot, mesh);
            }
        }
        if (epoch != resources.ResourceEpoch()) return false;
    }

    last_update_was_partial_ = false;
    changed_instances_.clear();
    motion_upload_ = copy_recorded_ = false;
    full_copy_pending_ = true;
    
    if (!ResizeBuffersIfNeeded(static_cast<u32>(instances.size()), 
                               static_cast<u32>(cluster_refs.size()))) {
        return false;
    }
    
    if (!UploadInstanceData(instances.data(), static_cast<u32>(instances.size()))) {
        return false;
    }
    
    if (!UploadClusterRefs(cluster_refs.data(), static_cast<u32>(cluster_refs.size()))) {
        return false;
    }
    
    instance_count_ = static_cast<u32>(instances.size());
    active_instance_count_ = activeCount;
    active_cluster_count_ = activeClusters;
    active_signature_ = activeSignature;
    cluster_ref_count_ = static_cast<u32>(cluster_refs.size());
    instance_data_cpu_ = std::move(instances);
    instance_local_extents_cpu_ = std::move(local_extents);
    geometry_revisions_ = std::move(geometry_revisions);
    geometry_signature_ = geometry_signature;
    source_scene_id_ = scene.SceneIdentity();
    source_revision_ = revision;
    layout_revision_ = layoutRevision;
    resource_epoch_ = epoch;
    pending_geometry_count_ = pendingGeometry;
    PublishSkinning();
    needs_full_rebuild_ = false;

    // [PassDebugView 排查] Rebind 完成摘要（实例/引用计数 + GPU 缓冲有效性）。
    PRIMAL_LOG_STREAM(Info, "Render")
        << "[SnapshotRebind] instances=" << instance_count_
        << " active=" << active_instance_count_
        << " clusterRefs=" << cluster_ref_count_
        << " staging=" << (instance_staging_buffer_ != rhi::handles::INVALID_RESOURCE ? "ok" : "INVALID")
        << " gpuBuffer=" << (instance_buffer_ != rhi::handles::INVALID_RESOURCE ? "ok" : "INVALID")
        << " clusterStaging=" << (cluster_ref_staging_buffer_ != rhi::handles::INVALID_RESOURCE ? "ok" : "INVALID")
        << std::endl;

    return true;
}

bool RenderSceneSnapshot::PartialUpdate(const RenderScene& scene,
                                        const utl::vector<game_entity::entity_id>& dirty_entities) {
    return UpdateInstances(scene, dirty_entities, std::nullopt);
}

bool RenderSceneSnapshot::RefreshTransforms(const RenderScene& scene, u64 expectedRevision, u32* missingGeometry) {
    return UpdateInstances(scene, {}, expectedRevision, missingGeometry);
}

bool RenderSceneSnapshot::UpdateInstances(const RenderScene& scene,
                                         const utl::vector<game_entity::entity_id>& dirty_entities,
                                         std::optional<u64> expectedRevision, u32* missingGeometry) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (missingGeometry) *missingGeometry = 0;

    auto fullRebind = [&]() {
        const bool rebound = Rebind(scene, expectedRevision, missingGeometry);
        if (!rebound && !(missingGeometry && *missingGeometry)) needs_full_rebuild_ = true;
        return rebound;
    };
    auto& resourceManager = nanite::NaniteResourceManager::Get();
    if (needs_full_rebuild_ || source_scene_id_ != scene.SceneIdentity() ||
        resource_epoch_ != resourceManager.ResourceEpoch()) return fullRebind();
    if (!expectedRevision && dirty_entities.empty() && !HasPendingGeometry()) {
        if (source_revision_ != scene.GeometryRevision()) return fullRebind();
        last_update_was_partial_ = false;
        return true;
    }

    // Validate the complete ordered scene before applying transform-only writes.
    // Any membership, geometry, material, cluster range or clean-transform change
    // takes the authoritative full extraction path.
    utl::vector<game_entity::entity_id> sortedDirty = dirty_entities;
    std::sort(sortedDirty.begin(), sortedDirty.end());
    if (std::adjacent_find(sortedDirty.begin(), sortedDirty.end()) != sortedDirty.end())
        return fullRebind();

    utl::vector<u32> changedIndices;
    utl::vector<InstanceData> changedInstances;
    changedIndices.reserve(sortedDirty.size());
    changedInstances.reserve(sortedDirty.size());
    u32 snapshotIndex = 0;
    u32 clusterOffset = 0;
    u32 matchedDirty = 0;
    u32 pendingGeometry = 0;
    u64 signature = 1469598103934665603ull;

    u64 revision{}, layoutRevision{};
    const auto proxies = scene.CopyProxies(&revision, &layoutRevision);
    if (expectedRevision && revision != *expectedRevision) return false;
    // A fixed draw tail was populated by Rebind. Accept only a prefix of
    // the same resident rows, never an insertion, reorder or material edit.
    const bool transition = layoutRevision > source_revision_;
    if (transition && (!expectedRevision || !transient_slots_ || !TransientUpdatesEnabled() ||
        !device_ || device_->GetPlatform() != rhi::RHIPlatform::Vulkan || HasPendingGeometry() ||
        proxies.empty() || proxies.size() == active_instance_count_ || proxies.size() > instance_count_ ||
        instance_count_ < transient_slots_ ||
        instance_count_ - std::min<size_t>(active_instance_count_, proxies.size()) > transient_slots_))
        return fullRebind();
    if (transition && instance_count_ > transient_slots_) {
        // A live tail larger than the reservation had no padding. Shrinking
        // such a tail also shrinks the authoritative physical cluster map.
        const auto& beforeTail = instance_data_cpu_[instance_count_ - transient_slots_ - 1];
        if (beforeTail.geometry_id == transient_geometry_ && !beforeTail.material_id) return fullRebind();
    }
    std::optional<nanite::NaniteResourceManager::GeometryView> resource;
    for (const RenderProxy& proxy : proxies) {
        const cluster::component_cache* cache = cluster::get(proxy.meshId);
        if (!cache || !cache->exists) {
            if (missingGeometry || transition) return fullRebind();
            continue;
        }
        const bool waking = snapshotIndex >= active_instance_count_;
        if (waking && !transition) return fullRebind();

        const InstanceData& current = instance_data_cpu_[snapshotIndex];
        // Consecutive instances share the resolved asset. A late binding
        // still gets polled, and the resource epoch is checked before commit.
        if (!resource || !resource->asset_resolved || !resource->gpu_mesh ||
            instance_data_cpu_[snapshotIndex - 1].geometry_id != cache->geometry_content_id)
            resource = resourceManager.GetOrCreateGeometryView(cache->geometry_content_id);
        if ((missingGeometry || transition) && (!resource || !resource->asset_resolved)) return fullRebind();
        const u32 clusterCount = resource ? resource->cluster_data.cluster_count : 0;
        if (resource && !resource->asset_resolved) ++pendingGeometry;
        const bool isDirty = std::binary_search(sortedDirty.begin(), sortedDirty.end(),
                                                game_entity::entity_id{proxy.entityId});
        if (isDirty) ++matchedDirty;

        if (waking) {
            if (current.entity_id != id::invalid_id || current.geometry_id != transient_geometry_ ||
                current.material_id || proxy.entityId == id::invalid_id) return fullRebind();
            // Skinning can be driven by a different entity (a shared rig).
            const auto* mesh = RenderMesh::GetByEntityId(proxy.entityId);
            if (mesh && mesh->HasSkinning()) return fullRebind();
        }
        if ((!waking && current.entity_id != proxy.entityId) || current.geometry_id != cache->geometry_content_id ||
            current.material_id != proxy.materialId || current.cluster_count != clusterCount ||
            current.cluster_start != clusterOffset || current.cluster_map_base != clusterOffset)
            return fullRebind();

        AppendGeometrySignature(signature, current, resource);
        const bool transformChanged = std::memcmp(&current.world_matrix, &proxy.transform,
                                                   sizeof(proxy.transform)) != 0;
        if (transformChanged && !expectedRevision && !isDirty) return fullRebind();
        const auto* pose = FindPose(sampled_poses_, current.entity_id);
        if (waking || transformChanged || pose != GetSkinPose(current.entity_id)) {
            InstanceData updated = current;
            updated.entity_id = proxy.entityId;
            UpdateInstanceTransformAndBounds(updated, proxy, resource, pose);
            changedIndices.push_back(snapshotIndex);
            changedInstances.push_back(updated);
        }
        clusterOffset += clusterCount;
        ++snapshotIndex;
    }

    std::optional<nanite::NaniteResourceManager::GeometryView> tail;
    if (transition) {
        tail = resourceManager.GetOrCreateGeometryView(transient_geometry_);
        if (!tail || !tail->asset_resolved || !tail->cluster_data.cluster_count) return fullRebind();
        // Match the entire padded signature, including revision and GPU
        // meshlet count. The physical cluster map must stay byte identical.
        u64 physical = signature;
        u32 offset = clusterOffset;
        for (u32 i = snapshotIndex; i < instance_count_; ++i) {
            const auto& old = instance_data_cpu_[i];
            if (old.geometry_id != transient_geometry_ || old.material_id ||
                old.cluster_start != offset || old.cluster_map_base != offset ||
                old.cluster_count != tail->cluster_data.cluster_count) return fullRebind();
            AppendGeometrySignature(physical, old, tail);
            offset += old.cluster_count;
            if (i >= active_instance_count_) continue;
            if (GetSkinPose(old.entity_id) || FindPose(sampled_poses_, old.entity_id)) return fullRebind();
            InstanceData empty{};
            empty.geometry_id = transient_geometry_;
            empty.cluster_start = empty.cluster_map_base = old.cluster_start;
            empty.cluster_count = old.cluster_count;
            empty.bounds_radius = std::numeric_limits<float>::lowest();
            changedIndices.push_back(i);
            changedInstances.push_back(empty);
        }
        if (physical != geometry_signature_ || offset != cluster_ref_count_) return fullRebind();
    } else if (snapshotIndex != active_instance_count_ || clusterOffset != active_cluster_count_ ||
               signature != active_signature_) return fullRebind();
    if (matchedDirty != sortedDirty.size() || pendingGeometry != pending_geometry_count_ ||
        resource_epoch_ != resourceManager.ResourceEpoch()) return fullRebind();

    // Both arrays follow snapshot order. Map each contiguous run once, without
    // overwriting clean gaps, and publish the CPU changes only after all maps succeed.
    // If another pose arrived before the previous one reached the queue,
    // staging still contains both edits. Copy it in full on the next submit.
    last_update_was_partial_ = false;
    full_copy_pending_ |= !changed_instances_.empty();
    changed_instances_.clear();
    copy_recorded_ = false;
    motion_upload_ = expectedRevision.has_value();
    for (u32 first = 0; first < changedIndices.size();) {
        u32 end = first + 1;
        while (end < changedIndices.size() && changedIndices[end] == changedIndices[end - 1] + 1)
            ++end;
        if (!UploadInstanceData(changedInstances.data() + first, end - first, changedIndices[first])) {
            changed_instances_.clear();
            full_copy_pending_ = true;
            needs_full_rebuild_ = true;
            return false;
        }
        changed_instances_.push_back({changedIndices[first], end - first});
        first = end;
    }
    previous_pose_ = GetDepthIdentity();
    if (transition) {
        instance_local_extents_cpu_.resize(snapshotIndex, tail->local_bounds.extent);
        geometry_revisions_.resize(snapshotIndex, tail->revision);
        if (cpu_stall_audit::Timing())
            PRIMAL_LOG_STREAM(Info, "Scene") << "[SnapshotTransient] previous=" << active_instance_count_
                << " active=" << snapshotIndex << " resident=" << instance_count_
                << " changed=" << changedIndices.size() << " retained_refs=" << cluster_ref_count_;
        active_instance_count_ = snapshotIndex;
        active_cluster_count_ = clusterOffset;
        active_signature_ = signature;
    }
    for (u32 i = 0; i < changedInstances.size(); ++i) {
        if (const auto* pose = FindPose(sampled_poses_, changedInstances[i].entity_id))
            instance_local_extents_cpu_[changedIndices[i]] = pose->extent;
        std::swap(instance_data_cpu_[changedIndices[i]], changedInstances[i]);
    }
    PublishSkinning();
    previous_transforms_ = std::move(changedInstances);
    source_revision_ = revision;
    layout_revision_ = layoutRevision;
    last_update_was_partial_ = !transition && (motion_upload_ || !dirty_entities.empty());
    if (motion_upload_ && !transition)
        PRIMAL_LOG_STREAM(Info, "Render") << "[SnapshotMotion] revision=" << revision
            << " instances=" << instance_count_ << " changed=" << changedIndices.size()
            << " ranges=" << changed_instances_.size();
    return true;
}


bool RenderSceneSnapshot::UploadInstanceData(const InstanceData* data, u32 count, u64 first_instance) {
    if (!data || count == 0) {
        return true;
    }
    
    const u64 data_size = count * sizeof(InstanceData);
    
    const u64 offset = first_instance * sizeof(InstanceData);
    void* mapped = device_->MapBuffer(instance_staging_buffer_, offset, data_size);
    if (!mapped) {
        return false;
    }
    
    std::memcpy(mapped, data, data_size);
    device_->UnmapBuffer(instance_staging_buffer_);
    
    return true;
}

bool RenderSceneSnapshot::UploadClusterRefs(const ClusterRef* refs, u32 count) {
    if (!refs || count == 0) {
        return true;
    }
    
    const u64 data_size = count * sizeof(ClusterRef);
    
    void* mapped = device_->MapBuffer(cluster_ref_staging_buffer_, 0, data_size);
    if (!mapped) {
        return false;
    }
    
    std::memcpy(mapped, refs, data_size);
    device_->UnmapBuffer(cluster_ref_staging_buffer_);
    
    return true;
}

bool RenderSceneSnapshot::ExtractSceneData(std::span<const RenderProxy> proxies,
                                          utl::vector<InstanceData>& out_instances,
                                          utl::vector<math::v3>& out_local_extents,
                                          utl::vector<u64>& out_revisions,
                                          utl::vector<ClusterRef>& out_cluster_refs,
                                          u64& out_geometry_signature,
                                          u32& out_pending_geometry_count, bool requireComplete) {
    out_instances.clear();
    out_local_extents.clear();
    out_cluster_refs.clear();
    out_geometry_signature = 1469598103934665603ull;
    out_pending_geometry_count = 0;

    out_instances.reserve(proxies.size());
    out_local_extents.reserve(proxies.size());
    out_revisions.reserve(proxies.size());

    auto& resource_manager = nanite::NaniteResourceManager::Get();

    for (const RenderProxy& proxy : proxies) {
        const cluster::component_cache* cluster_cache =
            cluster::get(proxy.meshId);

        // std::cout << "[RenderSceneSnapshot]   Proxy[" << proxyIndex << "] meshId=" << proxy.meshId
        //           << ", entity_id=" << proxy.entityId << std::endl;

        if (!cluster_cache || !cluster_cache->exists) {
            if (requireComplete) ++out_pending_geometry_count;
            // std::cout << "[RenderSceneSnapshot]     -> No cluster component or not exists" << std::endl;
            continue;
        }

        // std::cout << "[RenderSceneSnapshot]     -> Cluster found, geometry_content_id=" 
        //           << cluster_cache->geometry_content_id 
        //           << " (valid=" << (cluster_cache->geometry_content_id != id::invalid_id) << ")" << std::endl;

        InstanceData instance{};
        instance.geometry_id = cluster_cache->geometry_content_id;
        instance.material_id = proxy.materialId;
        instance.entity_id = proxy.entityId;
        instance.cluster_start = static_cast<u32>(out_cluster_refs.size());

        const auto resource = resource_manager.GetOrCreateGeometryView(cluster_cache->geometry_content_id);

        // [PassDebugView 排查] 每次全量重建打印收录摘要（实例数/cluster 数/世界平移）。
        {
            static u32 s_extractLog = 0;
            if (s_extractLog < 8) {
                ++s_extractLog;
                const math::v4 t = math::column(proxy.transform, 3);
                PRIMAL_LOG_STREAM(Info, "Render")
                    << "[SnapshotExtract] geom=" << instance.geometry_id
                    << " resource=" << (resource ? "ok" : "null")
                    << " clusterCount=" << (resource ? resource->cluster_data.cluster_count : 0u)
                    << " worldT=(" << t.x << "," << t.y << "," << t.z << ")" << std::endl;
            }
        }

        if (resource) {
            instance.cluster_count = resource->cluster_data.cluster_count;
            if (!resource->asset_resolved) ++out_pending_geometry_count;

            // CRITICAL: Initialize cluster_map_base to match cluster_start for compact layout
            // This assumes we are doing a full rebuild where cluster_refs is contiguous
            instance.cluster_map_base = instance.cluster_start;

            UpdateInstanceTransformAndBounds(instance, proxy, resource);
            instance.meshlet_base = 0;

            // std::cout << "[RenderSceneSnapshot]   geometry_id " << instance.geometry_id
            //           << " -> " << instance.cluster_count << " clusters" << std::endl;

            AppendClusterRefs(out_cluster_refs, instance, *resource);
        } else {
            if (requireComplete) ++out_pending_geometry_count;
            instance.cluster_count = 0;
            UpdateInstanceTransformAndBounds(instance, proxy, resource);
            instance.meshlet_base = 0;
        }

        out_instances.push_back(instance);
        out_revisions.push_back(resource && resource->asset_resolved ? resource->revision : 0);
        out_local_extents.push_back(
            (resource && resource->asset_resolved)
                ? resource->local_bounds.extent
                : math::v3{-1.f, -1.f, -1.f});
        AppendGeometrySignature(out_geometry_signature, instance, resource);
    }


    // std::cout << "[RenderSceneSnapshot] ExtractSceneData complete:" << std::endl;
    // std::cout << "  Valid cluster resources: " << valid_cluster_count << std::endl;
    // std::cout << "  Missing resources: " << missing_resource_count << std::endl;
    // std::cout << "  Total instances: " << out_instances.size() << std::endl;
    // std::cout << "  Total cluster refs: " << out_cluster_refs.size() << std::endl;

    return true;
}

void RenderSceneSnapshot::ResolveUpload(bool submitted) {
    if (submitted && copy_recorded_) {
        changed_instances_.clear();
        full_copy_pending_ = false;
    }
    copy_recorded_ = false;
}

bool RenderSceneSnapshot::UploadToGPUBuffers(rhi::RHICommandBuffer* cmd_buffer) {
    if (!cmd_buffer) {
        PRIMAL_LOG_STREAM(Error, "Scene") << "[RenderSceneSnapshot] UploadToGPUBuffers failed: null command buffer" << std::endl;
        return false;
    }

    if (!initialized_) {
        PRIMAL_LOG_STREAM(Error, "Scene") << "[RenderSceneSnapshot] UploadToGPUBuffers failed: not initialized" << std::endl;
        return false;
    }

    if (motion_upload_ && !full_copy_pending_) {
        u64 bytes = 0;
        for (const auto& range : changed_instances_) {
            const u64 offset = range.first * sizeof(InstanceData);
            const u64 size = range.count * sizeof(InstanceData);
            cmd_buffer->CopyBuffer(instance_staging_buffer_, instance_buffer_, offset, offset, size);
            bytes += size;
        }
        copy_recorded_ = true;
        PRIMAL_LOG_STREAM(Info, "Scene") << "[SnapshotCopy] instance_bytes=" << bytes << " cluster_bytes=0";
        return true;
    }
    // Copy instance data from staging buffer to GPU buffer
    // [PassDebugView 排查] 上传摘要一次性打印（实例/引用计数 + 缓冲有效性）。
    {
        static bool s_uploadLogged = false;
        if (!s_uploadLogged) {
            s_uploadLogged = true;
            PRIMAL_LOG_STREAM(Info, "Scene")
                << "[SnapshotUpload] instStaging="
                << (instance_staging_buffer_ != rhi::handles::INVALID_RESOURCE ? "ok" : "INVALID")
                << " instGpu=" << (instance_buffer_ != rhi::handles::INVALID_RESOURCE ? "ok" : "INVALID")
                << " instCount=" << instance_count_
                << " refStaging=" << (cluster_ref_staging_buffer_ != rhi::handles::INVALID_RESOURCE ? "ok" : "INVALID")
                << " refGpu=" << (cluster_ref_buffer_ != rhi::handles::INVALID_RESOURCE ? "ok" : "INVALID")
                << " refCount=" << cluster_ref_count_ << std::endl;
        }
    }
    if (instance_staging_buffer_ != rhi::handles::INVALID_RESOURCE &&
        instance_buffer_ != rhi::handles::INVALID_RESOURCE &&
        instance_count_ > 0) {
        u64 instance_data_size = instance_count_ * sizeof(InstanceData);
        u64 instance_buffer_capacity = instance_capacity_ * sizeof(InstanceData);

        /*
        PRIMAL_LOG_STREAM(Info, "Scene") << "[RenderSceneSnapshot] Buffer Check: count=" << instance_count_
                  << " capacity=" << instance_capacity_
                  << " needed=" << instance_data_size
                  << " available=" << instance_buffer_capacity << std::endl;
        */

        if (instance_data_size > instance_buffer_capacity) {
            PRIMAL_LOG_STREAM(Error, "Scene") << "[RenderSceneSnapshot] ERROR: Instance buffer too small! "
                      << "Need " << instance_data_size << " bytes but only have "
                      << instance_buffer_capacity << " bytes" << std::endl;
            return false;
        }

        cmd_buffer->CopyBuffer(instance_staging_buffer_, instance_buffer_, 0, 0, instance_data_size);

        // std::cout << "[RenderSceneSnapshot] Uploaded " << instance_count_
        //           << " instances (" << instance_data_size << " bytes) to GPU" << std::endl;
    }

    // Copy cluster ref data from staging buffer to GPU buffer
    if (cluster_ref_staging_buffer_ != rhi::handles::INVALID_RESOURCE &&
        cluster_ref_buffer_ != rhi::handles::INVALID_RESOURCE &&
        cluster_ref_count_ > 0) {

        u64 cluster_ref_size = cluster_ref_count_ * sizeof(ClusterRef);
        cmd_buffer->CopyBuffer(cluster_ref_staging_buffer_, cluster_ref_buffer_, 0, 0, cluster_ref_size);

        // std::cout << "[RenderSceneSnapshot] Uploaded " << cluster_ref_count_
        //           << " cluster refs (" << cluster_ref_size << " bytes) to GPU" << std::endl;
    }

    copy_recorded_ = true;
    return true;
}

} // namespace prism::graphics

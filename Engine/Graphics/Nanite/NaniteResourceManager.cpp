#include "NaniteResourceManager.h"
#include "NaniteStreamingManager.h"
#include "MeshletSynthesis.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHIGpuMesh.h"
#include "../RHI/Core/RHIGeometry.h"
#include <cmath>
#include <cstring>
#include "../../Content/ContentToEngine.h"
#include <iostream>
#include <cassert>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::nanite {

void NaniteStreamingManager::SetNaniteResourceManager(NaniteResourceManager* manager) {
    SetClusterSource([](void* context, id::id_type geometry, u32 index, rhi::RHIMeshlet& header) {
        auto* resources = static_cast<NaniteResourceManager*>(context);
        if (!resources || !resources->GetOrCreateResource(geometry)) return false;
        const auto assetOwner = content::acquire_rhi_mesh_asset(content::get_rhi_mesh_id(geometry));
        if (!assetOwner) return false;
        const auto& asset = *assetOwner;
        if (!asset.meshlets.empty()) {
            if (index >= asset.meshlets.size()) return false;
            header = asset.meshlets[index];
            return true;
        }
        SynthesizedMeshlets generated;
        SynthesizeMeshlets(asset, generated);
        if (index >= generated.meshlets.size()) return false;
        header = generated.meshlets[index];
        return true;
    }, manager);
}

NaniteRuntimeResource::NaniteRuntimeResource(id::id_type geo_id)
    : geometry_id(geo_id)
{
    // Pending geometry retains the legacy placeholder until the asset arrives.
    cluster_data = {1, 1};

    streaming_data.residency_buffer = rhi::handles::INVALID_RESOURCE;
    streaming_data.request_buffer = rhi::handles::INVALID_RESOURCE;
    streaming_data.last_access_frame = 0;
    streaming_data.is_resident = false;
}

NaniteRuntimeResource::~NaniteRuntimeResource() {
    // Do not delete gpu_mesh - it's owned by rhi_gpu_meshes in ContentToEngine.cpp
    // This is just a non-owning pointer to avoid circular dependencies
    gpu_mesh = nullptr;

    assert(streaming_data.residency_buffer == rhi::handles::INVALID_RESOURCE);
    assert(streaming_data.request_buffer == rhi::handles::INVALID_RESOURCE);
}

bool NaniteResourceManager::Initialize(rhi::RHIDeviceBase* device) {
    if (!device) return false;

    std::lock_guard<std::mutex> lock(mutex_);
    device_ = device;
    return true;
}

void NaniteResourceManager::Shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);

    for (auto& pair : resources_) {
        // gpu_mesh is owned by ContentToEngine, do NOT delete it here
        if (pair.second) {
            pair.second->gpu_mesh = nullptr;
        }

        if (pair.second && pair.second->streaming_data.residency_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(pair.second->streaming_data.residency_buffer);
            pair.second->streaming_data.residency_buffer = rhi::handles::INVALID_RESOURCE;
        }
        if (pair.second && pair.second->streaming_data.request_buffer != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(pair.second->streaming_data.request_buffer);
            pair.second->streaming_data.request_buffer = rhi::handles::INVALID_RESOURCE;
        }
    }

    resources_.clear();
    ref_counts_.clear();
    destroyed_resources_.clear();
    page_pool_.clear();
    device_ = nullptr;
    resource_epoch_.fetch_add(1, std::memory_order_release);
}

NaniteRuntimeResource* NaniteResourceManager::GetOrCreateResource(id::id_type geometry_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    return GetOrCreateResourceLocked(geometry_id);
}

std::optional<NaniteResourceManager::GeometryView>
NaniteResourceManager::GetOrCreateGeometryView(id::id_type geometry_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto* resource = GetOrCreateResourceLocked(geometry_id);
    if (!resource) return std::nullopt;
    return GeometryView{resource->cluster_data, resource->gpu_mesh,
                        resource->resolved_mesh_id_ != id::invalid_id,
                        resource->revision_, resource->local_bounds_};
}

std::optional<NaniteRuntimeResource::LocalBounds>
NaniteResourceManager::GetVertexBounds(id::id_type geometry_id, u64 revision) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = resources_.find(geometry_id);
    if (!revision || it == resources_.end() || it->second->revision_ != revision) return std::nullopt;
    return it->second->vertex_bounds_;
}

NaniteRuntimeResource* NaniteResourceManager::GetOrCreateResourceLocked(id::id_type geometry_id) {
    if (!device_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[NaniteResourceManager] Resource manager not initialized";
        return nullptr;
    }

    const auto it = resources_.find(geometry_id);
    if (it != resources_.end()) {
        auto& resource = *it->second;
        if (!resource.gpu_mesh) ResolveGeometryLocked(resource);
        return &resource;
    }
    if (destroyed_resources_.count(geometry_id)) return nullptr;

    auto resource = NaniteRuntimeResource::Create(geometry_id);
    if (!resource) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[NaniteResourceManager]   Failed to create resource object!" << std::endl;
        return nullptr;
    }
    ResolveGeometryLocked(*resource);
    auto* ptr = resource.get();
    const auto refs = ref_counts_.try_emplace(geometry_id, 1).first;
    resource->ref_count.store(refs->second, std::memory_order_relaxed);
    resources_[geometry_id] = std::move(resource);
    return ptr;
}

namespace {
rhi::AABB ComputeLocalBounds(const rhi::AABB& vertices, const rhi::RHIGpuMesh* mesh) {
    // GPU bounds come from the SDF header, which is zero for unbaked assets.
    if (mesh) {
        const f32* lo = mesh->GetBoundsMin();
        const f32* hi = mesh->GetBoundsMax();
        bool valid = true;
        for (u32 k = 0; k < 3; ++k) {
            valid &= std::isfinite(lo[k]) && std::isfinite(hi[k]) &&
                     std::abs(lo[k]) <= 1.e6f && std::abs(hi[k]) <= 1.e6f && hi[k] - lo[k] >= 1.e-6f;
        }
        if (valid) return {math::v3{lo[0], lo[1], lo[2]}, math::v3{hi[0], hi[1], hi[2]}};
    }

    return vertices;
}

// Compute once per resolved asset, even when the GPU mesh has an SDF volume.
// Planar meshes may have a zero extent along one axis.
rhi::AABB ComputeVertexBounds(const rhi::RHIMeshAsset& asset) {
    rhi::AABB box;
    if (asset.vertex_pages && asset.cluster_dag.HasDag()) {
        // The wire bounds cover the same vertices without reading every page.
        const auto* lo = asset.cluster_dag.mesh_aabb_min;
        const auto* hi = asset.cluster_dag.mesh_aabb_max;
        return {math::v3{lo[0], lo[1], lo[2]}, math::v3{hi[0], hi[1], hi[2]}};
    }
    constexpr u64 stride = 3 * sizeof(f32);
    if (u64(asset.num_vertices) * stride > asset.position_buffer.size()) return {};
    for (u32 i = 0; i < asset.num_vertices; ++i) {
        f32 p[3];
        std::memcpy(p, asset.position_buffer.data() + i * stride, stride);
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) return {};
        box.Expand(math::v3{p[0], p[1], p[2]});
    }
    return box;
}
} // namespace

void NaniteResourceManager::ResolveGeometryLocked(NaniteRuntimeResource& resource) {
    if (resource.resolved_mesh_id_ != id::invalid_id) {
        // A CPU-only import may precede the GPU device. Retry only that association.
        resource.gpu_mesh = content::get_rhi_gpu_mesh(resource.resolved_mesh_id_);
        return;
    }

    const auto meshId = content::get_rhi_mesh_id(resource.geometry_id);
    if (meshId == id::invalid_id) return;
    const auto assetOwner = content::acquire_rhi_mesh_asset(meshId);
    if (!assetOwner) return;
    const auto& asset = *assetOwner;
    u32 count = asset.cluster_dag.HasDag() ? asset.cluster_dag.LeafClusterCount()
                                           : static_cast<u32>(asset.meshlets.size());
    if (!count) {
        if (!asset.num_indices) return;
        SynthesizedMeshlets generated;
        SynthesizeMeshlets(asset, generated);
        if (generated.meshlets.empty()) return;
        count = static_cast<u32>(generated.meshlets.size());
    }

    auto* mesh = content::get_rhi_gpu_mesh(meshId);
    const auto vertices = ComputeVertexBounds(asset);
    if (vertices.IsValid())
        resource.vertex_bounds_ = NaniteRuntimeResource::LocalBounds{vertices.Center(), vertices.Size() * 0.5f};
    const auto box = ComputeLocalBounds(vertices, mesh);
    if (!box.IsValid()) return;
    resource.local_bounds_ = {box.Center(), box.Size() * 0.5f};
    resource.cluster_data = {count, count};
    resource.gpu_mesh = mesh;
    resource.resolved_mesh_id_ = meshId;
    resource.revision_ = next_geometry_revision_++;
}

void NaniteResourceManager::DestroyResource(NaniteRuntimeResource* resource) {
    // Caller MUST hold mutex_ — only caller is ReleaseGeometryRef which already
    // takes the lock. A lock_guard here would deadlock on a non-recursive
    // std::mutex (this was the bug: T4.6.5 part 18 Test 3 hung in cleanup
    // because cluster::remove → ReleaseGeometryRef → DestroyResource
    // attempted to re-lock the same mutex).
    //
    // Caller also owns the iterator+erases from resources_/ref_counts_, so
    // this function only destroys the GPU-side buffers. Doing the erase here
    // too invalidates the caller's iterator (UB on std::unordered_map).
    if (!resource || !device_) return;

    if (resource->gpu_mesh) {
        // gpu_mesh is owned by ContentToEngine — do not delete.
        resource->gpu_mesh = nullptr;
    }

    if (resource->streaming_data.residency_buffer != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(resource->streaming_data.residency_buffer);
        resource->streaming_data.residency_buffer = rhi::handles::INVALID_RESOURCE;
    }

    if (resource->streaming_data.request_buffer != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(resource->streaming_data.request_buffer);
        resource->streaming_data.request_buffer = rhi::handles::INVALID_RESOURCE;
    }
}

void NaniteResourceManager::AddGeometryRef(id::id_type geometry_id) {
    if (geometry_id == id::invalid_id) {
        return;
    }
    
    std::lock_guard<std::mutex> lock(mutex_);
    // A new component may bind the same still-loaded asset after Play/Stop.
    destroyed_resources_.erase(geometry_id);
    ref_counts_[geometry_id]++;
    if (const auto it = resources_.find(geometry_id); it != resources_.end()) it->second->AddRef();
}


void NaniteResourceManager::ReleaseGeometryRef(id::id_type geometry_id) {
    if (geometry_id == id::invalid_id) {
        return;
    }
    
    std::lock_guard<std::mutex> lock(mutex_);
    
    const auto refs = ref_counts_.find(geometry_id);
    if (refs == ref_counts_.end()) return;
    const auto remaining = --refs->second;
    if (const auto it = resources_.find(geometry_id); it != resources_.end()) {
        it->second->ref_count.fetch_sub(1, std::memory_order_relaxed);
        if (!remaining) {
            DestroyResource(it->second.get());
            resources_.erase(it);
        }
    }
    if (!remaining) {
        ref_counts_.erase(refs);
        destroyed_resources_.insert(geometry_id);
    }
}

void NaniteResourceManager::RequestClusterResidency(id::id_type geometry_id, u32 cluster_index) {
    std::lock_guard<std::mutex> lock(mutex_);
}

void NaniteResourceManager::UpdateResidency() {
    std::lock_guard<std::mutex> lock(mutex_);
}

void NaniteResourceManager::OnFrameEnd() {
    std::lock_guard<std::mutex> lock(mutex_);
}

void NaniteResourceManager::EvictPages(u64 target_memory) {
}

} // namespace prism::graphics::nanite

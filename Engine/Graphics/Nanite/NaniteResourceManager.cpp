#include "NaniteResourceManager.h"
#include "MeshletSynthesis.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHIGpuMesh.h"
#include "../../Content/ContentToEngine.h"
#include <iostream>
#include <cassert>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::nanite {

NaniteRuntimeResource::NaniteRuntimeResource(id::id_type geo_id)
    : geometry_id(geo_id)
    , ref_count(0)
    , gpu_mesh(nullptr)
{
    cluster_data.cluster_count = 0;
    cluster_data.meshlet_count = 0;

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
}

NaniteRuntimeResource* NaniteResourceManager::GetOrCreateResource(id::id_type geometry_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    // std::cout << "[NaniteResourceManager] GetOrCreateResource called for geometry_id: " << geometry_id << std::endl;

    if (!device_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[NaniteResourceManager] ERROR: ResourceManager not initialized! device_ is null" << std::endl;
        return nullptr;
    }

    if (destroyed_resources_.count(geometry_id) > 0) {
        // std::cout << "[NaniteResourceManager]   Resource was previously destroyed, returning nullptr" << std::endl;
        return nullptr;
    }

    auto it = resources_.find(geometry_id);
    if (it != resources_.end()) {
        // std::cout << "[NaniteResourceManager]   Resource already exists, returning cached instance" << std::endl;
        return it->second.get();
    }

    // std::cout << "[NaniteResourceManager]   Creating new resource..." << std::endl;

    auto resource = NaniteRuntimeResource::Create(geometry_id);
    if (!resource) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[NaniteResourceManager]   Failed to create resource object!" << std::endl;
        return nullptr;
    }

    graphics::rhi::RHIMeshAsset meshAsset;
    bool hasMeshletData = prism::content::get_rhi_mesh_asset(
        prism::content::get_rhi_mesh_id(geometry_id), meshAsset);

    // std::cout << "[NaniteResourceManager]   get_rhi_mesh_asset returned: " << hasMeshletData << std::endl;

    if (hasMeshletData) {
        // std::cout << "[NaniteResourceManager]   MeshAsset meshlets count: " << meshAsset.meshlets.size() << std::endl;
        // std::cout << "[NaniteResourceManager]   MeshAsset meshlet_vertices count: " << meshAsset.meshlet_vertices.size() << std::endl;
        // std::cout << "[NaniteResourceManager]   MeshAsset meshlet_triangles count: " << meshAsset.meshlet_triangles.size() << std::endl;
    } else {
        // std::cout << "[NaniteResourceManager]   get_rhi_mesh_asset returned false!" << std::endl;
    }

    if (hasMeshletData && !meshAsset.meshlets.empty()) {
        resource->cluster_data.cluster_count = static_cast<u32>(meshAsset.meshlets.size());
        resource->cluster_data.meshlet_count = static_cast<u32>(meshAsset.meshlets.size());
    } else if (hasMeshletData && meshAsset.num_indices > 0) {
        // No pre-baked MSHL section — synthesize meshlets from the index buffer
        // so cluster_count matches what GPUDrivenDrawPipeline will actually create.
        // Without this, RenderSceneSnapshot would only emit 1 cluster_ref per
        // instance, while the draw pipeline synthesizes N meshlets → only 1/N
        // of the geometry gets a cluster_map entry and the rest is never drawn.
        SynthesizedMeshlets synth;
        SynthesizeMeshlets(meshAsset, synth);
        resource->cluster_data.cluster_count = static_cast<u32>(synth.meshlets.size());
        resource->cluster_data.meshlet_count = static_cast<u32>(synth.meshlets.size());
    } else {
        resource->cluster_data.cluster_count = 1;
        resource->cluster_data.meshlet_count = 1;
    }

    // [PassDebugView/RG 修复] gpu_mesh 延迟重试：编辑器场景走异步 ImportMesh，
    // resource 创建瞬间 mesh 可能尚未 cooked——此前 null 被永久缓存，culling
    // bounds 全部退化为原点球 → 编辑器视锥剔除全拒 → GBuffer 空（异步时序
    // bug，2026-09-22 pass view 排查定位）。幂等重试：mesh cooked 后自动恢复。
    if (!resource->gpu_mesh) {
        const id::id_type rhiMeshId = prism::content::get_rhi_mesh_id(geometry_id);
        resource->gpu_mesh = prism::content::get_rhi_gpu_mesh(rhiMeshId);
        // 一次性诊断：定位编辑器路径 gpu_mesh=null 的确切断点。
        static bool s_gpuMeshRetryLogged = false;
        if (!s_gpuMeshRetryLogged) {
            s_gpuMeshRetryLogged = true;
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[GpuMeshRetry] geometry_id=" << geometry_id
                << " rhi_mesh_id=" << rhiMeshId
                << (rhiMeshId == id::invalid_id ? " (invalid mapping!)" : "")
                << " gpu_mesh=" << (resource->gpu_mesh ? "ok" : "null") << std::endl;
        }
    }
    
    if (resource->gpu_mesh) {
        // std::cout << "[NaniteResourceManager]   RHIGpuMesh obtained successfully" << std::endl;
        // std::cout << "[NaniteResourceManager]   GPU mesh has "
        //           << resource->gpu_mesh->GetMeshletCount() << " meshlets" << std::endl;
        // std::cout << "[NaniteResourceManager]   GPU mesh has "
        //           << resource->gpu_mesh->GetVertexCount() << " vertices" << std::endl;
        // std::cout << "[NaniteResourceManager]   GPU mesh has "
        //           << resource->gpu_mesh->GetIndexCount() << " indices" << std::endl;
    } else {
        // std::cout << "[NaniteResourceManager]   WARNING: get_rhi_gpu_mesh returned null!" << std::endl;
    }

    auto* ptr = resource.get();
    const auto refs = ref_counts_.try_emplace(geometry_id, 1).first;
    resource->ref_count.store(refs->second, std::memory_order_relaxed);
    resources_[geometry_id] = std::move(resource);

    // std::cout << "[NaniteResourceManager]   Resource created successfully with "
    //           << ptr->cluster_data.cluster_count << " clusters" << std::endl;

    return ptr;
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

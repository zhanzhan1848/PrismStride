#pragma once

#include "CommonHeaders.h"
#include "../RHI/Core/RHITypes.h"
#include <atomic>
#include <mutex>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace prism::graphics::rhi {
    class RHIDeviceBase;
    class RHIGpuMesh;
}

namespace prism::graphics::nanite {

class NaniteRuntimeResource {
public:
    struct ClusterData {
        u32 cluster_count;
        u32 meshlet_count;
    };
    
    struct LocalBounds {
        math::v3 center{};
        math::v3 extent{};
    };

    struct StreamingData {
        rhi::ResourceHandle residency_buffer;
        rhi::ResourceHandle request_buffer;
        u64 last_access_frame;
        bool is_resident;
    };
    
    id::id_type geometry_id;
    ClusterData cluster_data;
    StreamingData streaming_data;
    
    rhi::RHIGpuMesh* gpu_mesh{ nullptr };
    
    std::atomic<u32> ref_count{ 0 };

    ~NaniteRuntimeResource();
    
    void AddRef() { 
        ref_count.fetch_add(1, std::memory_order_relaxed); 
    }
    
    void Release();
    
private:
    friend class NaniteResourceManager;

    // A one-cluster placeholder is indistinguishable by count from a real
    // single meshlet. Only a successful asset lookup resolves the mapping.
    id::id_type resolved_mesh_id_{ id::invalid_id };
    LocalBounds local_bounds_{}; // Existing culling, shadow and SDF volume bounds.
    std::optional<LocalBounds> vertex_bounds_;
    u64 revision_{};
    
    NaniteRuntimeResource(id::id_type geometry_id);
    
    static std::unique_ptr<NaniteRuntimeResource> Create(id::id_type geometry_id) {
        return std::unique_ptr<NaniteRuntimeResource>(new NaniteRuntimeResource(geometry_id));
    }
};

class NaniteResourceManager {
public:
    static NaniteResourceManager& Get() {
        static NaniteResourceManager instance;
        return instance;
    }
    
    bool Initialize(rhi::RHIDeviceBase* device);
    void Shutdown();
    
    NaniteRuntimeResource* GetOrCreateResource(id::id_type geometry_id);

    // Counts, bounds and revision belong to the same resolved asset. Content
    // slots can be reused after teardown, so the numeric ID alone is insufficient.
    struct GeometryView {
        NaniteRuntimeResource::ClusterData cluster_data;
        const rhi::RHIGpuMesh* gpu_mesh;
        bool asset_resolved;
        u64 revision;
        NaniteRuntimeResource::LocalBounds local_bounds;
    };
    std::optional<GeometryView> GetOrCreateGeometryView(id::id_type geometry_id);
    // Only the resolved revision used by the snapshot is eligible. Never triggers mesh upload.
    std::optional<NaniteRuntimeResource::LocalBounds> GetVertexBounds(id::id_type geometry_id, u64 revision);
    u64 ResourceEpoch() const { return resource_epoch_.load(std::memory_order_acquire); }

    void DestroyResource(NaniteRuntimeResource* resource);
    
    void AddGeometryRef(id::id_type geometry_id);
    void ReleaseGeometryRef(id::id_type geometry_id);
    
    void RequestClusterResidency(id::id_type geometry_id, u32 cluster_index);
    void UpdateResidency();
    
    void OnFrameEnd();
    
private:
    rhi::RHIDeviceBase* device_{ nullptr };
    std::mutex mutex_;
    u64 next_geometry_revision_{1}; // assigned under mutex_, survives Shutdown
    std::atomic<u64> resource_epoch_{0}; // changes only when the entire cache is retired
    
    std::unordered_map<id::id_type, std::unique_ptr<NaniteRuntimeResource>> resources_;
    std::unordered_map<id::id_type, u32> ref_counts_;
    std::unordered_set<id::id_type> destroyed_resources_;
    
    struct Page {
        rhi::ResourceHandle gpu_buffer;
        u64 size;
        bool resident;
        u64 last_access_frame;
    };
    utl::vector<Page> page_pool_;
    
    NaniteRuntimeResource* GetOrCreateResourceLocked(id::id_type geometry_id);
    void ResolveGeometryLocked(NaniteRuntimeResource& resource);

    void UploadClusterData(NaniteRuntimeResource* resource);
    void EvictPages(u64 target_memory);
};

inline void NaniteRuntimeResource::Release() { 
    if (ref_count.fetch_sub(1, std::memory_order_relaxed) == 0) {
        NaniteResourceManager::Get().DestroyResource(this);
    }
}

} // namespace prism::graphics::nanite

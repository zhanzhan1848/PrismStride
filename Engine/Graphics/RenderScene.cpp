#include "RenderScene.h"
#include "Graphics/RenderPipeline/StreamingMesh.h"
#include <algorithm>
#include <cstring>

namespace prism::graphics {

void RenderScene::AddProxy(const RenderProxy& proxy) {
    std::lock_guard<std::mutex> lock(mutex_);
    proxies_.push_back(proxy);
    layout_revision_ = ++geometry_revision_;
}

void RenderScene::RemoveProxy(id::id_type entityId) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (u64 i = 0; i < proxies_.size(); ++i) {
        if (proxies_[i].entityId == entityId) {
            // Preserve registration order when a coarser LOD hides a part.
            std::move(proxies_.begin() + i + 1, proxies_.end(), proxies_.begin() + i);
            proxies_.erase(proxies_.size() - 1);
            layout_revision_ = ++geometry_revision_;
            return;
        }
    }
}

void RenderScene::UpdateProxy(id::id_type entityId, const RenderProxy& newProxy, id::id_type after) {
    std::lock_guard<std::mutex> lock(mutex_);
    // 线性查找并更新
    // 注意：如果 proxies_ 数量很大，这里需要优化（例如使用 map 索引或 spatial partitioning）
    for (auto& proxy : proxies_) {
        if (proxy.entityId == entityId) {
            if (proxy.entityId != newProxy.entityId || proxy.meshId != newProxy.meshId ||
                proxy.contentMeshId != newProxy.contentMeshId || proxy.materialId != newProxy.materialId ||
                proxy.technique != newProxy.technique || proxy.graphVariant != newProxy.graphVariant ||
                proxy.alpha_cutoff != newProxy.alpha_cutoff)
                layout_revision_ = ++geometry_revision_;
            else if (std::memcmp(&proxy.transform, &newProxy.transform, sizeof(proxy.transform)) != 0)
                ++geometry_revision_;
            proxy = newProxy;
            return;
        }
    }
    proxies_.push_back(newProxy);
    // A part reappearing after an LOD change must regain its original
    // position, otherwise every subsequent global cluster ID would shift.
    if (after != id::invalid_id) {
        auto previous = std::find_if(proxies_.begin(), proxies_.end(), [after](const auto& p) {
            return p.entityId == after;
        });
        if (previous != proxies_.end()) std::rotate(previous + 1, proxies_.end() - 1, proxies_.end());
    }
    layout_revision_ = ++geometry_revision_;
}

void RenderScene::AddLight(const RenderLight& light) {
    std::lock_guard<std::mutex> lock(mutex_);
    lights_.push_back(light);
}

void RenderScene::RemoveLight(id::id_type entityId) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (u64 i = 0; i < lights_.size(); ++i) {
        if (lights_[i].entityId == entityId) {
            lights_.erase(i);
            return;
        }
    }
}

void RenderScene::UpdateLight(id::id_type entityId, const RenderLight& newLight) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& light : lights_) {
        if (light.entityId == entityId) {
            light = newLight;
            return;
        }
    }
    lights_.push_back(newLight);
}

void RenderScene::SwapLights(utl::vector<RenderLight>& next) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::swap(lights_, next);
}

void RenderScene::ClearLights() {
    std::lock_guard<std::mutex> lock(mutex_);
    lights_.clear();
}

void RenderScene::AddReflectionPlane(const RenderReflectionPlane& plane) {
    std::lock_guard<std::mutex> lock(mutex_);
    reflectionPlanes_.push_back(plane);
}

void RenderScene::RemoveReflectionPlane(id::id_type entityId) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (u64 i = 0; i < reflectionPlanes_.size(); ++i) {
        if (reflectionPlanes_[i].entityId == entityId) {
            reflectionPlanes_.erase(i);
            return;
        }
    }
}

void RenderScene::UpdateReflectionPlane(id::id_type entityId, const RenderReflectionPlane& newPlane) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& plane : reflectionPlanes_) {
        if (plane.entityId == entityId) {
            plane = newPlane;
            return;
        }
    }
    reflectionPlanes_.push_back(newPlane);
}

utl::vector<const RenderProxy*> RenderScene::Cull(const rhi::Frustum& frustum) const {
    utl::vector<const RenderProxy*> visibleProxies;
    Cull(frustum, visibleProxies);
    return visibleProxies;
}

void RenderScene::Cull(const rhi::Frustum& frustum, utl::vector<const RenderProxy*>& outProxies) const {
    std::lock_guard<std::mutex> lock(mutex_);
#ifdef __EMSCRIPTEN__
    // TODO: frustum culling returns 0 visible on WASM, bypassing for now
    (void)frustum;
    if (outProxies.capacity() < outProxies.size() + proxies_.size()) {
        outProxies.reserve(outProxies.size() + proxies_.size());
    }
    for (const auto& proxy : proxies_) {
        outProxies.push_back(&proxy);
    }
    return;
#endif
    // 预估容量，避免频繁分配
    if (outProxies.capacity() < outProxies.size() + proxies_.size()) {
        outProxies.reserve(outProxies.size() + proxies_.size());
    }

    for (const auto& proxy : proxies_) {
        // 使用 RenderProxy 中存储的世界空间包围盒进行剔除
        if (proxy.worldAABB.IsValid()) {
            if (frustum.IsBoxVisible(proxy.worldAABB)) {
                outProxies.push_back(&proxy);
            }
        } else {
            // 如果 AABB 无效，保守起见认为可见，或者忽略（取决于策略）
            // 这里我们假设它是一个点，或者回退到简单的位置检查
            math::v3 position{math::elem(proxy.transform, 3, 0), math::elem(proxy.transform, 3, 1), math::elem(proxy.transform, 3, 2)};
            f32 radius = 1.0f; // 默认半径
            if (frustum.IsSphereVisible(position, radius)) {
                outProxies.push_back(&proxy);
            }
        }
    }
}

void RenderScene::Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!proxies_.empty()) layout_revision_ = ++geometry_revision_;
    proxies_.clear();
    lights_.clear();
}

// --- Streaming Mesh Management (Phase 9.3b) ---

id::id_type RenderScene::RegisterStreamingMesh(StreamingMesh* mesh, u32 slot,
                                                const math::v3& bounds_min,
                                                const math::v3& bounds_max) {
    std::lock_guard<std::mutex> lock(mutex_);
    StreamingMeshRecord rec{};
    rec.entity_id  = next_streaming_entity_id_++;
    rec.mesh       = mesh;
    rec.slot       = slot;
    rec.bounds_min = bounds_min;
    rec.bounds_max = bounds_max;
    rec.visible    = true;
    rec.tombstoned = false;
    rec.last_drawn_generation = 0;
    streaming_meshes_.push_back(rec);
    return rec.entity_id;
}

void RenderScene::UpdateStreamingMesh(id::id_type entity_id, u64 generation,
                                       const math::v3& bounds_min,
                                       const math::v3& bounds_max) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& r : streaming_meshes_) {
        if (r.entity_id == entity_id && !r.tombstoned) {
            if (r.mesh != nullptr) r.mesh->generation = generation;
            r.bounds_min = bounds_min;
            r.bounds_max = bounds_max;
            return;
        }
    }
}

void RenderScene::UnregisterStreamingMesh(id::id_type entity_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& r : streaming_meshes_) {
        if (r.entity_id == entity_id && !r.tombstoned) {
            r.tombstoned = true;
            return;
        }
    }
}

void RenderScene::ClearTombstonedStreamingMeshes() {
    std::lock_guard<std::mutex> lock(mutex_);
    // utl::vector has no iterator-based erase(begin,end); use swap-pop on the
    // raw pointer range. We iterate from the end so swap-pop from back is O(1)
    // per removal and preserves relative order of surviving records.
    u64 i = streaming_meshes_.size();
    while (i > 0) {
        --i;
        if (streaming_meshes_[i].tombstoned) {
            streaming_meshes_.erase_unordered(i);
        }
    }
}

} // namespace prism::graphics

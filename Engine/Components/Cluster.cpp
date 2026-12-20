#include "Cluster.h"
#include "Entity.h"
#include "Graphics/Nanite/NaniteResourceManager.h"
#include <deque>
#include "Engine/Common/CoreLogStream.h"

// Debug logging for reference counting operations
// Enable with -DCLUSTER_DEBUG_LOGGING compiler flag
#ifdef CLUSTER_DEBUG_LOGGING
#define CLUSTER_LOG(msg) PRIMAL_LOG_STREAM(Info, "Scene") << "[Cluster] " << msg << std::endl
#else
#define CLUSTER_LOG(msg) ((void)0)
#endif

namespace prism::cluster {

    namespace {
        // The low bits select storage. Keep the full ID in each slot so a
        // delayed update or remove cannot target the next owner of that slot.
        std::deque<component_cache> slots;

        component_cache* find(component c) {
            if (c == id::invalid_id) return nullptr;
            const auto slot = id::index(c);
            if (slot >= slots.size()) return nullptr;
            auto& cache = slots[slot];
            return cache.exists && cache.id == c ? &cache : nullptr;
        }
    }

    component create(init_info info, game_entity::entity entity) {
        assert(entity.is_valid());
        if (info.geometry_content_id == id::invalid_id) return id::invalid_id;
        const component c = entity.get_id();
        if (find(c)) return c;

        const auto slot = id::index(c);
        if (slots.size() <= slot) slots.resize(slot + 1);
        auto& cache = slots[slot];
        if (cache.exists) remove(cache.id);
        cache = {};
        cache.id = c;
        cache.geometry_content_id = info.geometry_content_id;
        cache.lod_bias = info.lod_bias;
        cache.forced_lod = info.forced_lod;
        cache.visibility_flags = info.visibility_flags;
        cache.exists = true;
        graphics::nanite::NaniteResourceManager::Get().AddGeometryRef(info.geometry_content_id);
        CLUSTER_LOG("create(): Added ref for geometry_id=" << info.geometry_content_id);
        return c;
    }

    void remove(component c) {
        auto* cache = find(c);
        if (!cache) return;
        if (cache->geometry_content_id != id::invalid_id)
            graphics::nanite::NaniteResourceManager::Get().ReleaseGeometryRef(cache->geometry_content_id);
        *cache = {};
    }

    const component_cache* get(component c) {
        return find(c);
    }

    void set_geometry(component c, id::id_type new_geometry_content_id) {
        auto* cache = find(c);
        if (!cache || cache->geometry_content_id == new_geometry_content_id) return;
        auto& resources = graphics::nanite::NaniteResourceManager::Get();
        if (cache->geometry_content_id != id::invalid_id) resources.ReleaseGeometryRef(cache->geometry_content_id);
        if (new_geometry_content_id != id::invalid_id) resources.AddGeometryRef(new_geometry_content_id);
        cache->geometry_content_id = new_geometry_content_id;
        cache->flags |= 0x01;
    }

    void set_lod_policy(component c, f32 lod_bias, s32 forced_lod) {
        if (auto* cache = find(c)) {
            cache->lod_bias = lod_bias;
            cache->forced_lod = forced_lod;
            cache->flags |= 0x02;
        }
    }

    void set_visibility_flags(component c, u32 flags) {
        if (auto* cache = find(c)) cache->visibility_flags = flags;
    }

    void update(const component_cache* caches, u32 count) {
        assert(caches && count);

        for (u32 i{ 0 }; i < count; ++i) {
            const auto& cache{ caches[i] };
            const component c{ cache.id };

            if (cache.flags & 0x01) {
                set_geometry(c, cache.geometry_content_id);
            }

            if (cache.flags & 0x02) {
                set_lod_policy(c, cache.lod_bias, cache.forced_lod);
            }
        }
    }

}

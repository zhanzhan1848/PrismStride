#pragma once

#include "Graphics/RenderPipeline/Modules/WorldSunLayers.h"
#include "Graphics/RenderPipeline/Modules/WorldShadowCull.h"
#include "ShadowSegments.h"
#include <bit>
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/Scene/WorldLightSnapshot.h"
#include <algorithm>
#include <cmath>

namespace prism::graphics::nanite {

// This is just the choice of depth producers. A small or out-of-view seed
// missed here stays in the main view. Only real triangles can hide geometry.
struct StaticOccluderSelection {
    struct Seed {
        u32 owner, cluster, triangles;
        math::v3 center;
        float radius;
    };
    SunCasterLayout layout;
    std::vector<Seed> seeds;
    std::vector<u32> segments;
    u64 generation{}, meshletRevision{};
    u32 clusterCount{};

    bool Eligible(u32 owner) const {
        return owner < layout.moving.size() && !layout.moving[owner];
    }

    bool Update(const RenderSceneSnapshot& snapshot, u64 revision, std::span<const u32> indices,
                std::span<const rhi::RHIMeshlet> meshlets, std::span<const WorldLightRecord> lights) {
        const auto instances = snapshot.ActiveInstances();
        if (!snapshot.GetDepthIdentity()[0] || snapshot.HasPendingGeometry() ||
            indices.size() < snapshot.ActiveClusterCount() || meshlets.empty()) return false;
        // Also exclude display meshes that were already present on the very
        // first frame. Match the full entity ID, including its generation.
        layout.UpdateFromSnapshot(snapshot, [lights](u32 entity) {
            return std::any_of(lights.begin(), lights.end(), [entity](const auto& light) {
                return light.identity[0] == entity;
            });
        });
        if (layout.fixed.empty()) return false;
        if (generation == layout.generation && meshletRevision == revision) return !seeds.empty();

        generation = 0;
        seeds.clear();
        for (const auto i : layout.fixed) {
            const auto& inst = instances[i];
            if (inst.cluster_start > snapshot.ActiveClusterCount() ||
                inst.cluster_count > snapshot.ActiveClusterCount() - inst.cluster_start) return false;
            const auto scale = world_shadow::RadiusScale(inst.world_matrix);
            for (u32 j = 0; j < inst.cluster_count; ++j) {
                const auto id = inst.cluster_start + j;
                if (indices[id] >= meshlets.size()) return false;
                const auto& m = meshlets[indices[id]];
                const float radius = std::bit_cast<float>(m.padding);
                if (!(radius > 2.f) || !m.triangle_count) continue;
                const auto center = rhi::math::TransformPoint(inst.world_matrix,
                    {m.center[0], m.center[1], m.center[2]});
                seeds.push_back({i, id, m.triangle_count, center, scale * radius});
            }
        }
        generation = layout.generation;
        meshletRevision = revision;
        return !seeds.empty();
    }

    bool Project(std::span<const InstanceData> owners, const math::m4x4& view,
                 const math::m4x4& projection, float forward, float farPlane, math::v2 jitter) {
        segments.clear();
        clusterCount = 0;
        const auto vp = projection * view;
        auto rowLength = [&](int i) {
            return rhi::math::Length(math::v3{math::elem(vp,0,i),math::elem(vp,1,i),math::elem(vp,2,i)});
        };
        const float sx = rowLength(0), sy = rowLength(1), sw = rowLength(3);
        const float gx = 1.001f + std::abs(jitter.x), gy = 1.001f + std::abs(jitter.y);
        for (const auto& seed : seeds) {
            const auto& inst = owners[seed.owner];
            // Don't introduce occluders excluded by the owner's near/far tests.
            const auto eye = rhi::math::TransformPoint(view, inst.bounds_center);
            const auto z = eye.z * forward;
            if (z + inst.bounds_radius < .001f || z > farPlane + inst.bounds_radius - .001f) continue;
            const auto p = seed.center;
            const auto clip = vp * math::v4{p.x, p.y, p.z, 1.f};
            const auto dw = sw * seed.radius;
            if (clip.w < -dw || (clip.w > dw &&
                (std::abs(clip.x) > gx * (clip.w + dw) + sx * seed.radius ||
                 std::abs(clip.y) > gy * (clip.w + dw) + sy * seed.radius))) continue;
            if (rhi::math::TransformPoint(view, p).z * forward > farPlane - .001f) continue;
            if (!shadow_segments::Append(seed.cluster, seed.triangles, segments)) return false;
            ++clusterCount;
        }
        return clusterCount != 0;
    }
};

} // namespace prism::graphics::nanite

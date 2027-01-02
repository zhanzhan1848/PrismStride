#pragma once

#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/Scene/WorldLightSnapshot.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <span>
#include <array>
#include <vector>

namespace prism::graphics::world_shadow {

inline bool ExcludedCaster(u32 entity, u32 exclude_entity_id) {
    return exclude_entity_id != ~0u && entity == exclude_entity_id;
}

using ShadowArgs = std::array<u32, 20>;

// Sort only within the caller's page, batch and coverage class. Each command
// starts at the prefix of the preceding buckets in that same list.
inline ShadowArgs BucketCasters(std::span<u32> pairs, std::span<const rhi::RHIMeshlet> headers, bool enabled) {
    ShadowArgs args{};
    const auto count = static_cast<u32>(pairs.size() / 2);
    if (!enabled || headers.empty()) return {384, count};
    auto bucket = [&](u32 id) {
        const u32 triangles = id < headers.size() ? headers[id].triangle_count : 128u;
        return triangles <= 8 ? 0u : triangles <= 16 ? 1u : triangles <= 32 ? 2u : triangles <= 64 ? 3u : 4u;
    };
    for (u32 i = 0; i < count; ++i) ++args[4 * bucket(pairs[2*i+1]) + 1];
    std::array<u32,5> offsets{};
    for (u32 i = 0, first = 0; i < 5; ++i) {
        args[4*i] = 24u << i;
        offsets[i] = args[4*i+3] = first;
        if (count && args[4*i+1] == count) {
            for (u32 j = i+1; j < 5; ++j) { args[4*j] = 24u << j; args[4*j+3] = count; }
            return args;
        }
        first += args[4*i+1];
    }
    std::vector<u32> sorted(pairs.size());
    for (u32 i = 0; i < count; ++i) {
        const auto id = pairs[2*i+1];
        const auto dst = offsets[bucket(id)]++;
        sorted[2*dst] = pairs[2*i];
        sorted[2*dst+1] = id;
    }
    std::copy(sorted.begin(), sorted.end(), pairs.begin());
    return args;
}

// OpaqueSegment also checks the current TLAS leaf and its display owner
// before ignoring a co-located shell. An atlas page cannot reproduce that
// test, so defer these lamps to the exact query. A sibling need not cast
// shadows itself, contribute intensity, or have been assigned a page.
inline bool HasCoincidentEmitter(std::span<const WorldLightRecord> lights, u32 index) {
    const auto& light = lights[index];
    if (light.identity[1] != 1u || light.cone_bias.z == 0.f) return false;
    const auto p = light.position_range;
    for (const auto& other : lights) {
        if (&other == &light || other.identity[1] != 1u || other.cone_bias.z == 0.f) continue;
        const auto q = other.position_range;
        if (p.x == q.x && p.y == q.y && p.z == q.z) return true;
    }
    return false;
}

struct PointVolume {
    math::v3 origin;
    float range;

    static PointVolume ForLight(math::v4 light, float receiverBias, u32 resolution) {
        // At a fixed major-axis depth the nearest texel centre can be
        // sqrt(2)/resolution farther from the lamp than the receiver.
        // Include the receiver's normal offset, plus a guard for rounding.
        const float radius = light.w > 0.f
            ? (light.w + std::abs(receiverBias)) * (1.f + 2.f / float(resolution)) : 0.f;
        return {{light.x, light.y, light.z}, radius};
    }

    // Matches CreatePointShadowViews (+X,-X,+Y,-Y,+Z,-Z). For a 90 degree
    // face, all four side planes use a normal of length sqrt(2). Keep every
    // intersecting face at edges and corners. Let the rasterizer handle the
    // biased near clip plane, including spheres containing the light.
    u32 Faces(math::v3 center, float radius) const {
        if (!(radius >= 0.f)) return 63u;
        const auto d = center - origin;
        const float x = std::abs(d.x), y = std::abs(d.y), z = std::abs(d.z);
        radius += 1e-5f * (1.f + radius + x + y + z +
                           std::abs(origin.x) + std::abs(origin.y) + std::abs(origin.z));
        const float reach = range + radius;
        if (range > 0.f && rhi::math::LengthSquared(d) > reach * reach) return 0;
        const float pad = 1.414214f * radius;
        const float tx = std::max(y,z) - pad, ty = std::max(z,x) - pad, tz = std::max(x,y) - pad;
        return (d.x >= tx ? 1u : 0u) | (-d.x >= tx ? 2u : 0u) |
               (d.y >= ty ? 4u : 0u) | (-d.y >= ty ? 8u : 0u) |
               (d.z >= tz ? 16u : 0u) | (-d.z >= tz ? 32u : 0u);
    }
};

// Upper bound for the spectral norm, including shear and nonuniform scale.
inline float RadiusScale(const math::m4x4& world) {
    float maxRow = 0.f, maxColumn = 0.f;
    for (u32 a = 0; a < 3; ++a) {
        float row = 0.f, column = 0.f;
        for (u32 b = 0; b < 3; ++b) {
            row += std::abs(math::elem(world, b, a));
            column += std::abs(math::elem(world, a, b));
        }
        maxRow = std::max(maxRow, row);
        maxColumn = std::max(maxColumn, column);
    }
    return std::sqrt(maxRow * maxColumn);
}

// Visit active clusters in their original order. A zero mask is never
// emitted. A null volume emits one shared, unculled stream for all pages.
template<class Emit, class Skip = std::nullptr_t>
bool VisitCasters(std::span<const InstanceData> instances, std::span<const u32> indices,
                  std::span<const rhi::RHIMeshlet> meshlets, u32 clusters,
                  const PointVolume* volume, bool ownsMesh, u32 entity, Emit emit, Skip skip = nullptr) {
    u32 next = 0;
    for (u32 owner = 0; owner < instances.size(); ++owner) {
        const auto& inst = instances[owner];
        if (inst.cluster_start != next || inst.cluster_count > clusters - next) return false;
        next += inst.cluster_count;
        if constexpr (!std::is_same_v<Skip, std::nullptr_t>) if (skip(owner)) continue;
        if (ownsMesh && ExcludedCaster(inst.entity_id, entity)) continue;
        const u32 faces = volume ? volume->Faces(inst.bounds_center, inst.bounds_radius) : 1u;
        if (!faces) continue;
        const float scale = volume ? RadiusScale(inst.world_matrix) : 0.f;
        for (u32 c = inst.cluster_start; c < next; ++c) {
            if (owner >= indices.size()) return false;
            const auto meshlet = indices[owner] + (c - inst.cluster_start);
            u32 mask = faces;
            if (volume) {
                if (meshlet >= meshlets.size()) return false;
                const auto& m = meshlets[meshlet];
                // The merged meshlet's padding carries a verified, outward-
                // rounded radius for rigid geometry. Deforming or unchecked
                // clusters conservatively inherit their instance's face set.
                if (m.padding) {
                    const auto center = rhi::math::TransformPoint(inst.world_matrix,
                        {m.center[0], m.center[1], m.center[2]});
                    mask &= volume->Faces(center, std::bit_cast<float>(m.padding) * scale);
                }
            }
            if (mask && !emit(owner, meshlet, mask)) return false;
        }
    }
    return next == clusters;
}

} // namespace prism::graphics::world_shadow

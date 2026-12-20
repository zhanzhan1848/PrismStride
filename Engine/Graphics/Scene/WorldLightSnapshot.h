#pragma once

#include "Graphics/RenderScene.h"
#include <algorithm>
#include <cmath>
#include "Graphics/RHI/Core/RHIMath.h"
#include <cstddef>
#include <span>

namespace prism::graphics {

// std430 mirrors WorldLights.glsl. identity[0] preserves the complete ECS
// entity ID (including generation), never the compact index in this array.
constexpr u32 kWorldLightRecordVersion = 2;
struct alignas(16) WorldLightRecord {
    math::v4 position_range;
    math::v4 color_intensity;
    math::v4 direction_outer;
    math::v4 cone_bias; // inner cosine, bias, owns display mesh, frame-local owner + 1
    u32 identity[4]; // entity, type (directional/point/spot/rectangle), casts shadow, physical units
    math::v4 half_right_area; // xyz world vector centre→right edge, w total area in m²
    math::v4 half_up_sides;   // xyz world vector centre→top edge, w two-sided flag
};
static_assert(sizeof(WorldLightRecord) == 112 && alignof(WorldLightRecord) == 16);
static_assert(offsetof(WorldLightRecord, color_intensity) == 16);
static_assert(offsetof(WorldLightRecord, direction_outer) == 32);
static_assert(offsetof(WorldLightRecord, cone_bias) == 48);
static_assert(offsetof(WorldLightRecord, identity) == 64);
static_assert(offsetof(WorldLightRecord, half_right_area) == 80);
static_assert(offsetof(WorldLightRecord, half_up_sides) == 96);

// Convert lumen-authored punctual lights to candela for both raster paths.
// The cosine-domain smoothstep integrates to half of the spot transition band.
inline float PunctualCandela(const RenderLight& light, float inner, float outer) {
    const float solidAngle = light.type == LightType::Point ? 4.f * 3.14159265f
        : 3.14159265f * ((1.f - inner) + (1.f - outer));
    return solidAngle > 0.f ? std::max(0.f, light.intensity) / solidAngle : 0.f;
}

inline std::vector<WorldLightRecord> PackWorldLights(std::span<const RenderLight> lights,
                                                      float legacyScale) {
    std::vector<WorldLightRecord> packed;
    packed.reserve(lights.size());
    for (const auto& light : lights) {
        const auto finite = [](math::v3 v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        };
        if (!finite(light.color) || !finite(light.position) || !finite(light.direction) ||
            !std::isfinite(light.intensity) || !std::isfinite(light.range) ||
            !std::isfinite(light.innerCone) || !std::isfinite(light.outerCone) ||
            !std::isfinite(light.shadowBias)) continue;
        u32 type;
        switch (light.type) {
        case LightType::Directional: type = 0; break;
        case LightType::Point: type = 1; break;
        case LightType::Spot: type = 2; break;
        case LightType::Area: type = 3; break;
        default: continue;
        }
        const float inner = std::clamp(light.innerCone, -1.f, 1.f);
        const float outer = std::clamp(light.outerCone, -1.f, inner);
        float intensity = std::max(0.f, light.intensity);
        math::v4 half_right{}, half_up{};
        if (type == 3) {
            const float area = light.widthMeters * light.heightMeters;
            if (!finite(light.rectangleRight) || light.widthMeters <= 0.f || light.heightMeters <= 0.f ||
                !(area > 0.f) || !std::isfinite(area) || rhi::math::Dot(light.direction, light.direction) <= 1e-10f) continue;
            const auto normal = rhi::math::Normalize(light.direction);
            const auto tangent = light.rectangleRight - normal * rhi::math::Dot(normal, light.rectangleRight);
            if (rhi::math::Dot(tangent, tangent) <= 1e-10f) continue;
            const auto axis = rhi::math::Normalize(tangent);
            const auto right = axis * (0.5f * light.widthMeters);
            const auto up = rhi::math::Cross(normal, axis) * (0.5f * light.heightMeters);
            half_right = {right.x, right.y, right.z, area};
            half_up = {up.x, up.y, up.z, light.twoSided ? 1.f : 0.f};
            if (!light.luminanceNits) intensity /= 3.14159265f * area * (light.twoSided ? 2.f : 1.f);
        } else if (!light.photometric) intensity *= legacyScale;
        else if (type == 1 || type == 2) intensity = PunctualCandela(light, inner, outer);
        if (!std::isfinite(intensity)) continue;
        packed.push_back({
            {light.position.x, light.position.y, light.position.z, light.range},
            {light.color.x, light.color.y, light.color.z, intensity},
            {light.direction.x, light.direction.y, light.direction.z, outer},
            {inner, std::max(0.f, light.shadowBias), (type == 1 || type == 3) && light.useEntityMeshAsEmitter ? 1.f : 0.f, 0.f},
            {light.entityId, type, light.castShadow ? 1u : 0u, (light.photometric || type == 3) ? 1u : 0u},
            half_right, half_up
        });
    }
    return packed;
}

} // namespace prism::graphics

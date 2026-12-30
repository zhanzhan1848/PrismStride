#pragma once
#include "SurfaceCacheTypes.h"
#include <array>
#include <cstring>
#include <vector>

namespace prism::graphics::lumen {

struct SurfaceReuseOwner {
    u32 entity, geometry, material;
    u64 materialDigest;
    math::m4x4 world;
    u64 geometryRevision{};
};

struct SurfaceReuseSnapshot {
    std::array<u64, 4> scene{};
    std::vector<SurfaceReuseOwner> owners;
    std::vector<SurfaceCacheCard> cards;
    std::array<u64, 5> bindings{};
    u64 geometry_signature{};
};

inline bool CanRetainSurfaceCard(const SurfaceReuseSnapshot& previous,
                                 const SurfaceReuseSnapshot& now, u32 index) {
    // GetDepthIdentity()[1] advances when any object moves. Check the actual
    // owner of this card instead, including its full entity generation.
    if (!now.scene[0] || previous.scene[0] != now.scene[0] ||
        previous.scene[2] != now.scene[2] ||
        (!now.geometry_signature && previous.scene[3] != now.scene[3]) || previous.bindings != now.bindings ||
        index >= previous.cards.size() || index >= now.cards.size()) return false;
    const auto& card = now.cards[index];
    const u32 owner = card.mesh_instance_id;
    if (!card.resolution || owner >= previous.owners.size() || owner >= now.owners.size() ||
        std::memcmp(&previous.cards[index], &card, sizeof(card))) return false;
    const auto& a = previous.owners[owner];
    const auto& b = now.owners[owner];
    // Adding or removing another owner changes the scene-wide signature.
    // Only a matching resolved asset revision can bridge that change.
    if (a.geometryRevision != b.geometryRevision ||
        (!b.geometryRevision && previous.geometry_signature != now.geometry_signature)) return false;
    return id::is_valid(b.entity) && id::is_valid(b.geometry) && id::is_valid(b.material) &&
           a.entity == b.entity && a.geometry == b.geometry && a.material == b.material &&
           b.materialDigest && a.materialDigest == b.materialDigest &&
           !std::memcmp(&a.world, &b.world, sizeof(b.world));
}

} // namespace prism::graphics::lumen

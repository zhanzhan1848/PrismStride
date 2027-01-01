#pragma once

#include "StaticOcclusion.h"

namespace prism::graphics::nanite {

enum class MixedBatchKind : u8 { Standard, StaticOpaque, SkinnedOpaque, Plain };

// Resolve in snapshot order. A reserved row can be resident in the draw map
// without a live entity, and a moving mesh is not necessarily a skinned mesh.
template<class Snapshot>
MixedBatchKind ClassifyMixedBatch(const Snapshot& snapshot, const StaticOccluderSelection& selection,
                                 std::span<const WorldLightRecord> lights, u32 owner, bool skinned63) {
    if (selection.Eligible(owner)) return MixedBatchKind::StaticOpaque;
    if (!skinned63 || owner >= selection.opaque.size() || !selection.opaque[owner])
        return MixedBatchKind::Plain;
    const auto instances = snapshot.ActiveInstances();
    if (owner >= instances.size()) return MixedBatchKind::Plain;
    const auto entity = instances[owner].entity_id;
    if (!snapshot.GetSkinPose(entity) || std::any_of(lights.begin(), lights.end(),
        [entity](const auto& light) { return light.identity[0] == entity; }))
        return MixedBatchKind::Plain;
    return MixedBatchKind::SkinnedOpaque;
}

} // namespace prism::graphics::nanite

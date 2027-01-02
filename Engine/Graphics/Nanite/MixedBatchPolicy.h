#pragma once

#include "CommonHeaders.h"

namespace prism::graphics::nanite {

enum class MixedBatchKind : u8 { Standard, StaticOpaque, SkinnedOpaque, Plain };

constexpr MixedBatchKind ClassifyMixedBatch(bool opaque, bool skinned, bool emitter) {
    if (!opaque || emitter) return MixedBatchKind::Plain;
    return skinned ? MixedBatchKind::SkinnedOpaque : MixedBatchKind::StaticOpaque;
}

} // namespace prism::graphics::nanite

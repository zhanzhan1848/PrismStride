#include "Graphics/RenderPipeline/Modules/WorldSunLayers.h"
#include "Graphics/RHI/Core/FrameSlotCompletion.h"
#include <cstdio>

int main() {
    using namespace prism::graphics;
    WorldCascadeSource original;
    original.sunId = 7001;
    original.sceneEpoch = 3;
    original.geometryDigest = 0x132493;
    original.projection[0] = 0x3f800000;
    rhi::FrameSlotCompletion fences;
    WorldCascadeResidency resident{original, fences.Serial(2), false};
    if (resident.Matches(original, true)) return 1;
    resident.encoded = true;
    // An unrelated slot can complete without granting access to slot 2.
    fences.Publish(1);
    if (resident.Matches(original, fences.CanReuse(2, resident.completionSerial))) return 2;
    fences.Publish(2);
    if (!resident.Matches(original, fences.CanReuse(2, resident.completionSerial))) return 3;
    auto rejects = [&](auto change) {
        auto candidate = original;
        change(candidate);
        return !resident.Matches(candidate, true);
    };
    if (!rejects([](auto& k){ ++k.shadowLodConfig; }) ||
        !rejects([](auto& k){ ++k.sunId; }) ||
        !rejects([](auto& k){ k.sceneEpoch = 0; }) ||
        !rejects([](auto& k){ ++k.sceneEpoch; }) ||
        !rejects([](auto& k){ ++k.geometryDigest; }) ||
        !rejects([](auto& k){ ++k.pipeline; }) ||
        !rejects([](auto& k){ ++k.depthTarget; }) ||
        !rejects([](auto& k){ ++k.sampledDepth; }) ||
        !rejects([](auto& k){ k.disableFrustumCull = true; })) return 4;
    for (size_t i = 0; i < original.casterBuffers.size(); ++i)
        if (!rejects([i](auto& k){ ++k.casterBuffers[i]; })) return 5;
    for (size_t i = 0; i < original.projection.size(); ++i)
        if (!rejects([i](auto& k){ ++k.projection[i]; })) return 6;

    SunCasterLayout layout;
    std::array<SunCaster, 3> rows{};
    rows[0].entity = 10;
    rows[1].entity = 11;
    rows[2].entity = 12;
    std::array<uint8_t, 3> animated{0,1,0};
    // A skin moves even when its world matrix stays constant.
    layout.Update(11, std::span(rows).first(2), std::span(animated).first(2));
    if (layout.generation != 1 || layout.fixed != std::vector<uint32_t>{0}) return 7;
    // Spawn an unmasked lamp with a pre-warmed cluster range.
    layout.Update(11, rows, animated);
    if (layout.generation != 1 || layout.moving != std::vector<uint8_t>{0,1,1}) return 8;
    ++rows[2].transform[12];
    layout.Update(11, rows, animated);
    if (layout.generation != 1) return 9;
    layout.Update(11, std::span(rows).first(2), std::span(animated).first(2));
    if (layout.generation != 1 || layout.moving.size() != 2) return 10;
    ++rows[0].transform[12];
    layout.Update(11, rows, animated);
    if (layout.generation != 2 || !layout.fixed.empty()) return 11;
    --rows[0].transform[12];
    layout.Update(11, rows, animated);
    if (layout.generation != 3 || layout.fixed != std::vector<uint32_t>{0}) return 12;
    ++rows[0].revision;
    layout.Update(11, rows, animated);
    if (layout.generation != 4 || !layout.fixed.empty()) return 13;
    layout.Update(12, rows, animated);
    if (layout.generation != 5 || layout.fixed != std::vector<uint32_t>{0,2}) return 14;
    ++rows[0].material;
    layout.Update(12, rows, animated);
    if (layout.generation != 6 || layout.fixed != std::vector<uint32_t>{2}) return 15;

    SunDepthReceipt depth;
    SunDepthKey key{original, 4, 5, 6, 7};
    depth.Record(key, fences.Serial(2));
    fences.Publish(2);
    if (depth.Reusable(key, fences, 2)) return 16;
    depth.Resolve(true, fences.Serial(2)); // Stale confirmation.
    if (depth.Reusable(key, fences, 2)) return 17;
    depth.Record(key, fences.Serial(2));
    depth.Resolve(false, fences.Serial(2)); // Rejected last draw.
    fences.Publish(2);
    if (depth.Reusable(key, fences, 2)) return 18;
    depth.Record(key, fences.Serial(2));
    depth.Resolve(true, fences.Serial(2));
    if (depth.Reusable(key, fences, 2)) return 19;
    fences.Publish(0);
    if (depth.Reusable(key, fences, 2)) return 20;
    fences.Publish(2);
    if (!depth.Reusable(key, fences, 2)) return 21;
    const auto stale = [&](auto change) {
        auto changed = key;
        change(changed);
        return !depth.Reusable(changed, fences, 2);
    };
    if (!stale([](auto& k){ ++k.source.shadowLodConfig; }) ||
        !stale([](auto& k){++k.materialTable;}) || !stale([](auto& k){++k.materialRevision;}) ||
        !stale([](auto& k){++k.elements;}) || !stale([](auto& k){++k.resources;}) ||
        !stale([](auto& k){++k.source.projection[14];})) return 22;
    depth.Record(key, 0);
    depth.Resolve(true, 0);
    depth.Complete(true); // Synchronous path without a frame slot publisher.
    const rhi::FrameSlotCompletion none;
    if (!depth.Reusable(key, none, 1)) return 23;
    depth.Complete(false);
    if (depth.Reusable(key, none, 1)) return 24;
    std::puts("World cascade residency, moving layers and slot completion passed");
    return 0;
}

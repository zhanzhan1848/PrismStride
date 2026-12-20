#include "Graphics/RenderPipeline/Modules/WorldCascadeResidency.h"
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
    if (!rejects([](auto& k){ ++k.sunId; }) ||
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
    std::puts("World cascade residency and slot completion passed");
    return 0;
}

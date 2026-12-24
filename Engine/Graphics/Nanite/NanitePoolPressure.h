#pragma once

#include "Graphics/VirtualTexture/MemoryPressure.h"
#include "Graphics/RHI/Core/RHIPoolPressure.h"

namespace primal::graphics::nanite {

class NaniteStreamingManager;

// Consume each newly completed graphics prefix once. Read the real heap
// even when a test supplies a lower ceiling.
class NanitePoolPressure {
public:
    using Bytes = u64;
    using Sample = rhi::PoolBudget;
    struct Result {
        unsigned limit{2};
        Bytes expected{}, returned{}, before{}, after{}, lastUse{};
        const char* action{"hold"};
    };
    Sample Read(NaniteStreamingManager& manager);
    Result Apply(NaniteStreamingManager& manager, Bytes completed, const Sample& sample,
                 bool deferWithdrawal = false, bool allowRecovery = true);

private:
    // P7's protected floor plus one optional allocation. The floor never
    // contributes bytes to the potential release or to recovery growth.
    vt::MemoryPressure control_{2};
    Sample previous_{};
};

} // namespace primal::graphics::nanite

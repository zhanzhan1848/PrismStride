#pragma once
#include "RHITypes.h"

namespace primal::graphics::rhi {

class RHIDeviceBase;

// An optional buffer must have independent backing in the sampled heap.
// A missing buffer keeps the heap and growth cost known during recovery.
struct PoolBudget {
    u64 used{}, budget{}, block{};
    int heap{-1};
};

PoolBudget ReadVulkanPoolBudget(RHIDeviceBase& device, ResourceHandle handle, PoolBudget previous);
bool ReturnVulkanPoolBuffer(RHIDeviceBase& device, ResourceHandle handle, u64 last, u64 completed,
                            int heap, u64& before, u64& after);

} // namespace primal::graphics::rhi

#pragma once
#include "RHICaptureBridge.h"

// Optional diagnostic projection, separate from device vtables and TextureResolve.
// No inference of backing identity from the RHI handle or import name.
namespace prism::graphics::rhicapture {
struct GraphMemory {
    u64 object{}, allocation{}, block{}, offset{}, bytes{}, blockBytes{}, alignment{};
    u32 memoryType{}, layout{};
    bool hasLayout{};
    u64 requirementsBytes{};
    u32 memoryTypeBits{};
    bool dedicatedRequired{}, dedicatedPreferred{}, dedicatedAllocation{};
};
using GraphMemoryFn = bool (*)(rhi::RHIDeviceBase&, rhi::ResourceHandle, bool, GraphMemory&);
inline GraphMemoryFn& GraphMemorySlot(rhi::RHIPlatform platform) {
    static std::array<GraphMemoryFn, 8> slots{};
    return slots[static_cast<u8>(platform) & 7u];
}
} // namespace prism::graphics::rhicapture

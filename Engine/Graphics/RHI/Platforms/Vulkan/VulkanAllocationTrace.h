#pragma once
#include "Engine/Common/CoreLogStream.h"
#include <vk_mem_alloc.h>
#include <cstdlib>
#include <cstring>

namespace prism::graphics::rhi {

// Trace actual VMA object lifetime, including deferred GC. Capture the block
// before destruction. A shared suballocation does not release its whole block.
inline bool TraceAllocations() {
    static const bool enabled = [] {
        const auto* value = std::getenv("PRIMAL_P1_VMA_EVENTS");
        return value && !std::strcmp(value, "1");
    }();
    return enabled;
}

inline void TraceAllocation(VmaAllocator allocator, VmaAllocation allocation, const char* name, bool create) {
    if (!TraceAllocations() || !allocation) return;
    if (create && name) vmaSetAllocationName(allocator, allocation, name);
    VmaAllocationInfo2 info{};
    vmaGetAllocationInfo2(allocator, allocation, &info);
    u64 block{};
    static_assert(sizeof(info.allocationInfo.deviceMemory) <= sizeof(block));
    std::memcpy(&block, &info.allocationInfo.deviceMemory, sizeof(info.allocationInfo.deviceMemory));
    PRIMAL_LOG_STREAM(Info, "RHI") << "[VmaLifetime] " << (create ? "create" : "release")
        << " block=" << block << " offset=" << info.allocationInfo.offset
        << " bytes=" << info.allocationInfo.size << " block_bytes=" << info.blockSize
        << " dedicated=" << int(info.dedicatedMemory)
        << " name=" << (info.allocationInfo.pName ? info.allocationInfo.pName : "<unnamed>") << std::endl;
}
} // namespace prism::graphics::rhi

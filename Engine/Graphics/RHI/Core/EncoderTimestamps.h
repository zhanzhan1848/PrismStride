#pragma once

#include "RHITypes.h"
#include <vector>

namespace prism::graphics::rhi {

class RHICommandBuffer;

// Owned by a graph query slot. The backend borrows it only while recording
// a pass. A graphics encoder has distinct vertex and fragment intervals.
struct EncoderTimestamps {
    struct Range { u32 pass, encoder; const char* stage; u32 start, end; };
    std::vector<Range> ranges;
    QueryPoolHandle pool = handles::INVALID_QUERY_POOL;
    u32 pass{}, encoder{}, first{}, next{}, capacity{};
    u64 frame{}, epoch{}, lastEnd{};
    u32 graph{};
    bool complete{};

    bool Allocate(u32 count) {
        if (!complete || next + count > capacity) {
            complete = false;
            return false;
        }
        next += count;
        return true;
    }

    // Independent of the Vulkan pass audit, which can coexist in one binary.
    using Bind = void (*)(RHICommandBuffer*, EncoderTimestamps*);
    inline static Bind bindMetal = nullptr;
};

} // namespace prism::graphics::rhi

#pragma once

#include "VulkanCommon.h"
#include <bit>
#include <cstdint>
#include <string>

namespace prism::graphics::rhi {
class VulkanDevice;

// Test hosts open a short, single-threaded capture. Other threads, render frames,
// and ordinary processes keep the null pointer and never query a clock or a heap.
namespace upload_audit {
using Count = std::uint64_t;

struct Metric {
    Count calls{}, ns{}, maxNs{}, errors{};
    int firstError{};
};

// Per VMA memory type. A host-visible allocation may intentionally be unmapped.
struct Placement {
    Count allocations{}, mapped{}, vmaBytes{};
    void Add(Count bytes, const void* mapping) {
        ++allocations;
        mapped += mapping != nullptr;
        vmaBytes += bytes;
    }
};

struct Group {
    // Nonzero payloads, indexed by ceil(log2(bytes)). 1 byte is bucket 0.
    // The last bucket also handles uint64_t sizes above 2^63 without shifting by 64.
    struct SizeBucket { Count requests{}, bytes{}; };
    SizeBucket sizes[65]{};
    Placement destination[VK_MAX_MEMORY_TYPES]{}, staging[VK_MAX_MEMORY_TYPES]{};
    Count requests{}, bytes{}, largest{}, staged{}, mappedWrites{};
    Metric create, stagingCreate, zero, copy, flush, submit, idle, fence;
    void Request(Count size) {
        auto& bucket = sizes[std::bit_width(size - 1)];
        ++bucket.requests;
        bucket.bytes += size;
        ++requests;
        bytes += size;
        if (size > largest) largest = size;
    }
};

struct Session {
    std::string path;
    const char* label{};
    Count begin{}, loadNs{}, geometryNs{}, decodeNs{}, materialsNs{}, sdfNs{}, initNs{};
    Count uploadNs{}, capacity{}, reserve{}, highWater{}, overflows{}, pending{}, readbackBytes{};
    Count textureCalls{}, diffuseSources{}, errors{}, fingerprint{};
    bool geometry{}, materials{}, textureDestination{}, textureStaging{}, sharedLinear{}, fixture{};
    const char* sdf{"unobserved"};
    Group vertex, index, texture, ring, fallback;
    VmaAllocation ringAllocation{}; // Test fixture keeps the pool alive through End.
    Group* command{}; // Only the exact Submit/Wait pair under test.
};

extern thread_local constinit Session* active;
Count Now();
bool Requested();
void Begin(const char* label);
void End(VulkanDevice& device);
// Only for the isolated upload fixtures. A failed wait cannot authorize
// destroying objects in use, publishing a layout or retrying the upload.
[[noreturn]] void StopProbe(const char* reason, int result);
void RequireCoherentStaging(VmaAllocator allocator, VmaAllocation allocation);
inline Count Start(const void* enabled) { return enabled ? Now() : 0; }
void Record(Metric& metric, Count start, int result = 0);
} // namespace upload_audit
} // namespace prism::graphics::rhi

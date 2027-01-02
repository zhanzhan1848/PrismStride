#pragma once

#include "Engine/Graphics/RHI/Core/P2GeometryPagePool.h"
#include "Engine/Graphics/RHI/Core/RHITypes.h"

#include <cstdint>
#include <vector>

namespace prism::graphics::rhi {
class RHIDeviceBase;
}

namespace prism::graphics::rhi::p2_geometry {

// One unpublished vertex target. Indices stay on the caller's mapped path.
struct GeometryBatchItem {
    u64 resourceId = 0;
    u32 generation = 0;
    ResourceHandle buffer = handles::INVALID_RESOURCE;
    u64 dstOffset = 0;
    u64 dstCapacity = 0;
    const void* src = nullptr;
    u64 srcBytes = 0;
    u64 payloadBytes = 0;
};

struct GeometryGpuCopy {
    ResourceHandle buffer = handles::INVALID_RESOURCE;
    u64 dstOffset = 0;
    u64 size = 0;
    const void* src = nullptr;
};

struct GeometryBatchHooks {
    // Test double. When null, the Vulkan device submit is used.
    bool (*submit)(void* ctx, const GeometryGpuCopy* copies, u32 count, u64* outTicket) = nullptr;
    void* ctx = nullptr;
};

struct GeometryBatchLimits {
    u32 maxSubmits = 4;
    u64 maxBytesPerSubmit = 16ull * 1024ull * 1024ull;
};

struct GeometryBatchReport {
    bool ok = false;
    u32 batched = 0;
    u32 fallback = 0;
    u32 submitCount = 0;
    u64 ticket = 0;
    u64 poolTicket = 0;
    u64 payloadBytes = 0;
    u32 pageId = 0;
    u32 pageGeneration = 0;
    std::vector<u32> batchedIndices;
    std::vector<u32> fallbackIndices;
};

// Enqueue into a page pool, submit one or a few GPU batches, wait each batch fence.
// Budget misses are reported as fallback indices (caller uses UpdateBufferData).
// Any other rejection or a failed submit sets ok=false; the caller must destroy
// every unpublished target.
GeometryBatchReport RunGeometryLoadBatch(
    RHIDeviceBase* device,
    const GeometryBatchItem* items,
    u32 count,
    const PoolConfig& config,
    const GeometryBatchHooks* hooks = nullptr,
    GeometryBatchLimits limits = {});

bool RecordAndSubmitPoolBatch(P2GeometryPagePool& pool, const u32* requestIds, u32 requestCount,
                              u32 frameSlot, u64& outTicket);

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
// The automatic paged loader may keep direct writes when a frame owns the ring.
bool CanStagePagedGeometry(RHIDeviceBase* device);
#endif

bool SubmitDeviceGeometryCopies(RHIDeviceBase* device, const GeometryGpuCopy* copies, u32 count,
                                u64& outTicket);

void LogGeometryBatchStatus(const char* status, const char* reason, const GeometryBatchReport& report,
                            u32 meshCount);

} // namespace prism::graphics::rhi::p2_geometry

#include "P2GeometryLoadBatch.h"

#include "Engine/Common/CoreLogStream.h"
#include "Engine/Graphics/RHI/Core/P2UploadFeatures.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace prism::graphics::rhi::p2_upload {

bool GeometryBatchUploadImplemented() {
    return true;
}

} // namespace prism::graphics::rhi::p2_upload

namespace prism::graphics::rhi::p2_geometry {
namespace {

struct Queued {
    u32 itemIndex = 0;
    u32 requestId = 0;
    u64 payload = 0;
    SliceView slice{};
    std::vector<u8> bytes;
};

} // namespace

bool RecordAndSubmitPoolBatch(P2GeometryPagePool& pool, const u32* requestIds, u32 requestCount,
                              u32 frameSlot, u64& outTicket) {
    outTicket = 0;
    if (!requestIds || requestCount == 0) return false;
    u32 batchId = 0;
    if (!pool.OpenBatch(batchId)) return false;
    for (u32 i = 0; i < requestCount; ++i) {
        if (!pool.AttachRequest(batchId, requestIds[i])) return false;
    }
    std::vector<u32> pages;
    for (u32 i = 0; i < requestCount; ++i) {
        SliceView slice{};
        if (!pool.QueryRequestSlice(requestIds[i], slice)) return false;
        if (std::find(pages.begin(), pages.end(), slice.pageId) == pages.end()) {
            pages.push_back(slice.pageId);
        }
    }
    for (u32 pageId : pages) {
        if (!pool.BeginPageRecording(pageId) || !pool.RecordEncodeRef(pageId)) return false;
    }
    return pool.SubmitBatch(batchId, frameSlot, outTicket) == SubmitStatus::Ok && outTicket != 0;
}

void LogGeometryBatchStatus(const char* status, const char* reason, const GeometryBatchReport& report,
                            u32 meshCount) {
    PRIMAL_LOG_STREAM(Info, "Scene")
        << "[P2GeometryBatch] status=" << (status ? status : "empty")
        << " reason=" << (reason ? reason : "none")
        << " meshes=" << meshCount
        << " batched=" << report.batched
        << " fallback=" << report.fallback
        << " submits=" << report.submitCount
        << " ticket=" << report.ticket
        << " pool_ticket=" << report.poolTicket
        << " page=" << report.pageId
        << " page_generation=" << report.pageGeneration
        << " bytes=" << report.payloadBytes
        << std::endl;
}

#if !defined(ENABLE_VULKAN) || !ENABLE_VULKAN
bool SubmitDeviceGeometryCopies(RHIDeviceBase*, const GeometryGpuCopy*, u32, u64& outTicket) {
    outTicket = 0;
    return false;
}
#endif

GeometryBatchReport RunGeometryLoadBatch(
    RHIDeviceBase* device,
    const GeometryBatchItem* items,
    u32 count,
    const PoolConfig& config,
    const GeometryBatchHooks* hooks,
    GeometryBatchLimits limits) {
    GeometryBatchReport report{};
    report.ok = true;
    if (count == 0) return report;
    if (!items || limits.maxSubmits == 0 || limits.maxBytesPerSubmit == 0) {
        report.ok = false;
        return report;
    }

    P2GeometryPagePool pool(config);
    std::vector<Queued> queued;
    queued.reserve(count);

    auto seal = [&]() {
        report.batched = static_cast<u32>(report.batchedIndices.size());
        report.fallback = static_cast<u32>(report.fallbackIndices.size());
        return report;
    };

    auto flushGroup = [&](std::vector<Queued>& group) -> bool {
        if (group.empty()) return true;
        if (report.submitCount >= limits.maxSubmits) return false;
        std::vector<u32> requestIds;
        std::vector<GeometryGpuCopy> copies;
        requestIds.reserve(group.size());
        copies.reserve(group.size());
        u64 bytes = 0;
        for (auto& item : group) {
            if (!pool.PeekRequestBytes(item.requestId, item.bytes) || item.bytes.size() != item.payload) {
                return false;
            }
            requestIds.push_back(item.requestId);
            GeometryGpuCopy copy{};
            copy.buffer = items[item.itemIndex].buffer;
            copy.dstOffset = items[item.itemIndex].dstOffset;
            copy.size = item.payload;
            copy.src = item.bytes.data();
            copies.push_back(copy);
            bytes += item.payload;
        }
        u64 poolTicket = 0;
        const u32 frameSlot = report.submitCount % 3u;
        if (!RecordAndSubmitPoolBatch(pool, requestIds.data(), static_cast<u32>(requestIds.size()),
                                      frameSlot, poolTicket)) {
            return false;
        }
        u64 deviceTicket = 0;
        bool submitted = false;
        if (hooks && hooks->submit) {
            submitted = hooks->submit(hooks->ctx, copies.data(), static_cast<u32>(copies.size()), &deviceTicket);
        } else {
            submitted = SubmitDeviceGeometryCopies(device, copies.data(), static_cast<u32>(copies.size()),
                                                   deviceTicket);
        }
        if (!submitted || deviceTicket == 0) {
            pool.AdvanceCompletedTicket(poolTicket, false);
            return false;
        }
        if (!pool.AdvanceCompletedTicket(poolTicket, true)) return false;
        pool.ReclaimReadyPages();
        if (report.pageId == 0) {
            report.pageId = group.front().slice.pageId;
            report.pageGeneration = group.front().slice.pageGeneration;
        }
        report.ticket = deviceTicket;
        report.poolTicket = poolTicket;
        report.payloadBytes += bytes;
        ++report.submitCount;
        for (const auto& item : group) report.batchedIndices.push_back(item.itemIndex);
        PRIMAL_LOG_STREAM(Info, "RHI")
            << "[P2GeometryBatch] submit ticket=" << deviceTicket
            << " pool_ticket=" << poolTicket
            << " copies=" << group.size()
            << " bytes=" << bytes
            << " page=" << group.front().slice.pageId
            << " page_generation=" << group.front().slice.pageGeneration
            << std::endl;
        return true;
    };

    auto flushOne = [&]() -> bool {
        if (queued.empty()) return true;
        if (report.submitCount >= limits.maxSubmits) return false;
        std::vector<Queued> group;
        u64 bytes = 0;
        while (!queued.empty()) {
            const u64 next = queued.front().payload;
            if (!group.empty() && bytes + next > limits.maxBytesPerSubmit) break;
            if (next > limits.maxBytesPerSubmit) {
                pool.CancelRequest(queued.front().requestId);
                report.fallbackIndices.push_back(queued.front().itemIndex);
                queued.erase(queued.begin());
                continue;
            }
            bytes += next;
            group.push_back(std::move(queued.front()));
            queued.erase(queued.begin());
        }
        return flushGroup(group);
    };

    for (u32 i = 0; i < count; ++i) {
        const GeometryBatchItem& item = items[i];
        if (!item.src || item.payloadBytes == 0 || item.srcBytes < item.payloadBytes ||
            item.buffer == handles::INVALID_RESOURCE) {
            report.ok = false;
            return seal();
        }
        if (item.payloadBytes > limits.maxBytesPerSubmit) {
            report.fallbackIndices.push_back(i);
            continue;
        }

        UploadRequestDesc desc{};
        desc.resourceId = item.resourceId;
        desc.resourceGeneration = item.generation;
        desc.dstOffset = item.dstOffset;
        desc.dstCapacityBytes = item.dstCapacity;
        desc.payloadBytes = item.payloadBytes;
        desc.src = item.src;
        desc.srcBytes = item.srcBytes;

        u32 requestId = 0;
        SliceView slice{};
        EnqueueStatus status = pool.EnqueueCopy(desc, requestId, slice);
        if (status == EnqueueStatus::RejectedBudget && !queued.empty()) {
            while (!queued.empty() && report.submitCount < limits.maxSubmits) {
                if (!flushOne()) {
                    report.ok = false;
                    return seal();
                }
            }
            status = pool.EnqueueCopy(desc, requestId, slice);
        }
        if (status == EnqueueStatus::RejectedBudget) {
            report.fallbackIndices.push_back(i);
            continue;
        }
        if (status != EnqueueStatus::Ok || !slice.valid) {
            report.ok = false;
            return seal();
        }
        Queued entry{};
        entry.itemIndex = i;
        entry.requestId = requestId;
        entry.payload = item.payloadBytes;
        entry.slice = slice;
        queued.push_back(std::move(entry));
    }

    while (!queued.empty()) {
        if (report.submitCount >= limits.maxSubmits) {
            for (const auto& entry : queued) {
                pool.CancelRequest(entry.requestId);
                report.fallbackIndices.push_back(entry.itemIndex);
            }
            queued.clear();
            break;
        }
        if (!flushOne()) {
            report.ok = false;
            return seal();
        }
    }
    return seal();
}

} // namespace prism::graphics::rhi::p2_geometry

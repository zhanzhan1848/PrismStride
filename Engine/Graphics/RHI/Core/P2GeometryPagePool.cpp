#include "P2GeometryPagePool.h"

#include "Engine/Graphics/RHI/Core/FrameSlotCompletion.h"

#include <algorithm>
#include <cstring>

namespace prism::graphics::rhi::p2_geometry {
namespace {

struct Request {
    u32 id = 0;
    u32 batchId = 0;
    u32 pageId = 0;
    u64 pageOffset = 0;
    u64 payloadBytes = 0;
    u64 reservedSpan = 0;
    u64 resourceId = 0;
    u32 resourceGeneration = 0;
    u64 dstOffset = 0;
    u64 dstEnd = 0;
    bool cancelled = false;
    bool submitted = false;
};

struct Page {
    u32 id = 0;
    u32 generation = 1;
    PageState state = PageState::Idle;
    bool dedicated = false;
    std::vector<u8> storage;
    u64 bump = 0;
    u32 openEncodeRefs = 0;
    std::vector<u64> inFlightTickets;
    u64 lastSubmitTicket = 0;
    std::string isolateReason;
};

struct Batch {
    u32 id = 0;
    std::vector<u32> requestIds;
    bool recording = false;
    bool submitted = false;
    bool cancelled = false;
    u64 submitTicket = 0;
    u32 frameSlot = UINT32_MAX;
};

u64 AlignUp(u64 value, u64 alignment) {
    if (alignment <= 1) {
        return value;
    }
    const u64 mask = alignment - 1;
    return (value + mask) & ~mask;
}

bool AddOverflow(u64 a, u64 b, u64& out) {
    out = a + b;
    return out < a;
}

Page* FindPage(std::vector<Page>& pages, u32 pageId) {
    for (auto& page : pages) {
        if (page.id == pageId) {
            return &page;
        }
    }
    return nullptr;
}

Request* FindRequest(std::vector<Request>& requests, u32 requestId) {
    for (auto& request : requests) {
        if (request.id == requestId) {
            return &request;
        }
    }
    return nullptr;
}

bool TargetsOverlap(const Request& a, const Request& b) {
    if (a.cancelled || b.cancelled) {
        return false;
    }
    if (a.resourceId != b.resourceId || a.resourceGeneration != b.resourceGeneration) {
        return false;
    }
    return !(a.dstEnd <= b.dstOffset || b.dstEnd <= a.dstOffset);
}

void IsolatePage(Page& page, const char* reason) {
    page.state = PageState::Isolated;
    page.isolateReason = reason ? reason : "isolated";
}

void ResetPageToIdle(Page& page) {
    if (page.state == PageState::Isolated) {
        return;
    }
    ++page.generation;
    page.bump = 0;
    page.openEncodeRefs = 0;
    page.inFlightTickets.clear();
    page.lastSubmitTicket = 0;
    page.isolateReason.clear();
    std::fill(page.storage.begin(), page.storage.end(), 0u);
    page.state = PageState::Idle;
    page.dedicated = false;
}

void TryMarkPageReclaimable(Page& page) {
    if (page.state == PageState::Isolated) {
        return;
    }
    if (page.openEncodeRefs != 0 || !page.inFlightTickets.empty()) {
        return;
    }
    if (page.state == PageState::InFlight || page.state == PageState::Recording ||
        page.state == PageState::Filling) {
        page.state = PageState::Reclaimable;
    }
}

} // namespace

struct P2GeometryPagePool::Impl {
    explicit Impl(PoolConfig cfg) : config(std::move(cfg)) {
        if (config.logicalPageSizeBytes == 0) {
            config.logicalPageSizeBytes = kLogicalPage512KiB;
        }
        if (config.totalBudgetBytes == 0) {
            config.totalBudgetBytes = kDesktopGeometryStagingBudgetBytes;
        }
        if (config.copyAlignmentBytes == 0) {
            config.copyAlignmentBytes = 16u;
        }
    }

    bool tryAllocatePage(u64 needBytes, bool forceDedicated, u32& outPageId) {
        const u64 capacity = forceDedicated ? std::max(needBytes, config.logicalPageSizeBytes)
                                            : config.logicalPageSizeBytes;
        if (needBytes > capacity) {
            return false;
        }
        if (bytesCommitted + capacity > config.totalBudgetBytes) {
            return false;
        }

        Page page{};
        page.id = nextPageId++;
        page.dedicated = forceDedicated || needBytes > config.logicalPageSizeBytes;
        page.storage.resize(static_cast<size_t>(capacity));
        page.state = PageState::Filling;
        pages.push_back(std::move(page));

        bytesCommitted += capacity;
        peakBytesCommitted = std::max(peakBytesCommitted, bytesCommitted);
        outPageId = pages.back().id;
        return true;
    }

    void onTicketCompleted(u64 ticket) {
        provenCompletedTicket = std::max(provenCompletedTicket, ticket);
        for (auto& page : pages) {
            if (page.state == PageState::Isolated) {
                continue;
            }
            auto& flights = page.inFlightTickets;
            flights.erase(std::remove_if(flights.begin(), flights.end(),
                                         [ticket](u64 value) { return value <= ticket; }),
                          flights.end());
            TryMarkPageReclaimable(page);
        }

    }

    mutable std::mutex mutex;
    PoolConfig config;
    GraphicsSubmissionTimeline timeline;
    FrameSlotCompletion slotCompletion;

    u32 nextRequestId = 1;
    u32 nextBatchId = 1;
    u32 nextPageId = 1;
    u64 bytesCommitted = 0;
    u64 peakBytesCommitted = 0;
    u64 reclaimCount = 0;
    u64 cancelCount = 0;
    u64 submitCount = 0;
    u64 provenCompletedTicket = 0;

    bool injectSubmitFailure = false;
    std::vector<u32> injectLostReceiptPages;
    std::vector<u32> injectTimeoutPages;

    std::vector<Page> pages;
    std::vector<Request> requests;
    std::vector<Batch> batches;
    std::vector<TargetDeferral> deferredTargets;
    std::vector<std::pair<u64, u32>> deadTargets;
};

P2GeometryPagePool::P2GeometryPagePool(PoolConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

P2GeometryPagePool::~P2GeometryPagePool() = default;

PoolConfig P2GeometryPagePool::ConfigDesktop(u64 logicalPageSizeBytes) {
    PoolConfig cfg{};
    cfg.totalBudgetBytes = kDesktopGeometryStagingBudgetBytes;
    cfg.logicalPageSizeBytes =
        logicalPageSizeBytes != 0 ? logicalPageSizeBytes : kLogicalPage512KiB;
    return cfg;
}

PoolConfig P2GeometryPagePool::ConfigDiscrete6GiB(u64 logicalPageSizeBytes) {
    PoolConfig cfg{};
    cfg.totalBudgetBytes = kDiscrete6GiBGeometryStagingBudgetBytes;
    cfg.logicalPageSizeBytes =
        logicalPageSizeBytes != 0 ? logicalPageSizeBytes : kLogicalPage512KiB;
    return cfg;
}

EnqueueStatus P2GeometryPagePool::EnqueueCopy(const UploadRequestDesc& desc, u32& outRequestId,
                                              SliceView& outSlice) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    outRequestId = 0;
    outSlice = {};

    if (desc.payloadBytes == 0) {
        return EnqueueStatus::RejectedZeroLength;
    }
    if (!desc.src || desc.srcBytes < desc.payloadBytes) {
        return EnqueueStatus::RejectedInvalidSource;
    }

    u64 dstEnd = 0;
    if (AddOverflow(desc.dstOffset, desc.payloadBytes, dstEnd)) {
        return EnqueueStatus::RejectedOverflow;
    }
    if (desc.dstCapacityBytes != 0 && dstEnd > desc.dstCapacityBytes) {
        return EnqueueStatus::RejectedBounds;
    }

    const u64 align = impl_->config.copyAlignmentBytes;
    const u64 alignedPayload = AlignUp(desc.payloadBytes, align);
    u64 span = 0;
    if (AddOverflow(alignedPayload, impl_->config.tailPaddingBytes, span)) {
        return EnqueueStatus::RejectedOverflow;
    }

    u32 pageId = 0;
    Page* page = nullptr;
    const bool needDedicated = span > impl_->config.logicalPageSizeBytes;
    for (auto& candidate : impl_->pages) {
        if (candidate.state == PageState::Isolated) {
            continue;
        }
        if (candidate.state != PageState::Idle && candidate.state != PageState::Filling) {
            continue;
        }
        if (needDedicated || candidate.dedicated) {
            continue;
        }
        const u64 alignedBump = AlignUp(candidate.bump, align);
        if (alignedBump + span <= candidate.storage.size()) {
            page = &candidate;
            pageId = candidate.id;
            break;
        }
    }

    if (!page) {
        if (!impl_->tryAllocatePage(span, needDedicated, pageId)) {
            return EnqueueStatus::RejectedBudget;
        }
        page = FindPage(impl_->pages, pageId);
    } else if (page->state == PageState::Idle) {
        page->state = PageState::Filling;
    }

    if (!page) {
        return EnqueueStatus::RejectedBudget;
    }
    if (page->state == PageState::Isolated) {
        return EnqueueStatus::RejectedIsolatedPage;
    }

    const u64 alignedBump = AlignUp(page->bump, align);
    const u64 newBump = alignedBump + span;
    if (newBump > page->storage.size()) {
        return EnqueueStatus::RejectedBudget;
    }

    std::memcpy(page->storage.data() + alignedBump, desc.src, static_cast<size_t>(desc.payloadBytes));
    if (newBump > alignedBump + desc.payloadBytes) {
        std::memset(page->storage.data() + alignedBump + desc.payloadBytes, 0,
                    static_cast<size_t>(newBump - (alignedBump + desc.payloadBytes)));
    }
    page->bump = newBump;
    if (page->state == PageState::Idle) {
        page->state = PageState::Filling;
    }

    Request request{};
    request.id = impl_->nextRequestId++;
    request.pageId = pageId;
    request.pageOffset = alignedBump;
    request.payloadBytes = desc.payloadBytes;
    request.reservedSpan = span;
    request.resourceId = desc.resourceId;
    request.resourceGeneration = desc.resourceGeneration;
    request.dstOffset = desc.dstOffset;
    request.dstEnd = dstEnd;
    impl_->requests.push_back(request);

    outRequestId = request.id;
    outSlice.pageId = pageId;
    outSlice.pageGeneration = page->generation;
    outSlice.requestId = request.id;
    outSlice.pageOffset = alignedBump;
    outSlice.payloadBytes = desc.payloadBytes;
    outSlice.reservedSpan = span;
    outSlice.valid = true;
    return EnqueueStatus::Ok;
}

bool P2GeometryPagePool::CancelRequest(u32 requestId) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Request* request = FindRequest(impl_->requests, requestId);
    if (!request || request->cancelled || request->submitted) {
        return false;
    }
    request->cancelled = true;
    ++impl_->cancelCount;

    Page* page = FindPage(impl_->pages, request->pageId);
    if (!page || page->state == PageState::Isolated) {
        return true;
    }

    bool hasLive = false;
    for (const auto& other : impl_->requests) {
        if (other.pageId == page->id && !other.cancelled && !other.submitted &&
            other.id != requestId) {
            hasLive = true;
            break;
        }
    }
    if (!hasLive && page->openEncodeRefs == 0 && page->inFlightTickets.empty()) {
        if (page->state == PageState::Filling || page->state == PageState::Recording) {
            ResetPageToIdle(*page);
        }
    }
    return true;
}

bool P2GeometryPagePool::OpenBatch(u32& outBatchId) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Batch batch{};
    batch.id = impl_->nextBatchId++;
    batch.recording = true;
    impl_->batches.push_back(batch);
    outBatchId = batch.id;
    return true;
}

bool P2GeometryPagePool::AttachRequest(u32 batchId, u32 requestId) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Batch* batch = nullptr;
    for (auto& candidate : impl_->batches) {
        if (candidate.id == batchId) {
            batch = &candidate;
            break;
        }
    }
    Request* request = FindRequest(impl_->requests, requestId);
    if (!batch || !request || batch->submitted || batch->cancelled || request->cancelled ||
        request->submitted || request->batchId != 0) {
        return false;
    }

    for (u32 attachedId : batch->requestIds) {
        const Request* attached = FindRequest(impl_->requests, attachedId);
        if (attached && TargetsOverlap(*attached, *request)) {
            return false;
        }
    }

    request->batchId = batchId;
    batch->requestIds.push_back(requestId);
    return true;
}

bool P2GeometryPagePool::BeginPageRecording(u32 pageId) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Page* page = FindPage(impl_->pages, pageId);
    if (!page || page->state == PageState::Isolated) {
        return false;
    }
    if (page->state == PageState::Idle) {
        return false;
    }
    if (page->state == PageState::Filling) {
        page->state = PageState::Recording;
    }
    return page->state == PageState::Recording || page->state == PageState::InFlight;
}

bool P2GeometryPagePool::RecordEncodeRef(u32 pageId) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Page* page = FindPage(impl_->pages, pageId);
    if (!page || page->state == PageState::Isolated) {
        return false;
    }
    if (page->state == PageState::Filling) {
        page->state = PageState::Recording;
    }
    if (page->state != PageState::Recording && page->state != PageState::InFlight) {
        return false;
    }
    ++page->openEncodeRefs;
    return true;
}

SubmitStatus P2GeometryPagePool::SubmitBatch(u32 batchId, u32 frameSlot, u64& outTicket) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    outTicket = 0;
    Batch* batch = nullptr;
    for (auto& candidate : impl_->batches) {
        if (candidate.id == batchId) {
            batch = &candidate;
            break;
        }
    }
    if (!batch || batch->submitted || batch->cancelled) {
        return SubmitStatus::RejectedInvalidBatch;
    }
    if (batch->requestIds.empty()) {
        return SubmitStatus::RejectedEmpty;
    }

    for (u32 requestId : batch->requestIds) {
        Request* request = FindRequest(impl_->requests, requestId);
        if (!request || request->cancelled) {
            return SubmitStatus::RejectedInvalidBatch;
        }
        for (u32 otherId : batch->requestIds) {
            if (otherId == requestId) {
                continue;
            }
            const Request* other = FindRequest(impl_->requests, otherId);
            if (other && TargetsOverlap(*request, *other)) {
                return SubmitStatus::RejectedOverlapInBatch;
            }
        }
    }

    for (auto& page : impl_->pages) {
        if (std::find(impl_->injectLostReceiptPages.begin(), impl_->injectLostReceiptPages.end(),
                      page.id) != impl_->injectLostReceiptPages.end() ||
            std::find(impl_->injectTimeoutPages.begin(), impl_->injectTimeoutPages.end(),
                      page.id) != impl_->injectTimeoutPages.end()) {
            IsolatePage(page, "fault_injected_pre_submit");
        }
    }
    impl_->injectLostReceiptPages.clear();
    impl_->injectTimeoutPages.clear();

    if (impl_->injectSubmitFailure) {
        impl_->injectSubmitFailure = false;
        return SubmitStatus::RejectedFaultSubmitFailure;
    }

    if (!impl_->slotCompletion.Publish(frameSlot)) {
        return SubmitStatus::RejectedInvalidBatch;
    }

    const u64 ticket = impl_->timeline.Commit(impl_->slotCompletion, frameSlot);
    if (ticket == 0) {
        return SubmitStatus::RejectedInvalidBatch;
    }

    std::vector<u32> touchedPages;
    for (u32 requestId : batch->requestIds) {
        Request* request = FindRequest(impl_->requests, requestId);
        if (!request) {
            continue;
        }
        request->submitted = true;
        Page* page = FindPage(impl_->pages, request->pageId);
        if (!page || page->state == PageState::Isolated) {
            continue;
        }
        if (std::find(touchedPages.begin(), touchedPages.end(), page->id) == touchedPages.end()) {
            touchedPages.push_back(page->id);
        }
    }

    for (u32 pageId : touchedPages) {
        Page* page = FindPage(impl_->pages, pageId);
        if (!page || page->state == PageState::Isolated) {
            continue;
        }
        if (page->openEncodeRefs > 0) {
            page->openEncodeRefs = 0;
        }
        page->inFlightTickets.push_back(ticket);
        page->lastSubmitTicket = ticket;
        page->state = PageState::InFlight;
    }

    batch->submitted = true;
    batch->recording = false;
    batch->submitTicket = ticket;
    batch->frameSlot = frameSlot;
    outTicket = ticket;
    ++impl_->submitCount;
    return SubmitStatus::Ok;
}

bool P2GeometryPagePool::NotifySlotPublished(u32 frameSlot) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->slotCompletion.Publish(frameSlot);
}

bool P2GeometryPagePool::NotifySlotComplete(u32 frameSlot, bool waitSucceeded) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!waitSucceeded) {
        return false;
    }
    if (!impl_->timeline.Poll(impl_->slotCompletion, frameSlot)) {
        return false;
    }
    impl_->onTicketCompleted(impl_->timeline.Completed());
    return true;
}

bool P2GeometryPagePool::AdvanceCompletedTicket(u64 ticket, bool success) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!success) {
        for (auto& batch : impl_->batches) {
            if (batch.submitTicket == ticket && batch.submitted) {
                for (u32 requestId : batch.requestIds) {
                    Request* request = FindRequest(impl_->requests, requestId);
                    if (!request) {
                        continue;
                    }
                    Page* page = FindPage(impl_->pages, request->pageId);
                    if (page) {
                        IsolatePage(*page, "fault_completion_failed");
                    }
                }
            }
        }
        return false;
    }
    if (ticket == 0 || ticket > impl_->timeline.Submitted()) {
        return false;
    }
    impl_->onTicketCompleted(ticket);
    if (ticket == impl_->timeline.Submitted()) {
        impl_->timeline.CompleteLatest(ticket, true);
    }
    return true;
}

u32 P2GeometryPagePool::ReclaimReadyPages() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    u32 reclaimed = 0;
    for (auto& page : impl_->pages) {
        if (page.state != PageState::Reclaimable) {
            continue;
        }
        if (page.openEncodeRefs != 0 || !page.inFlightTickets.empty()) {
            continue;
        }
        ResetPageToIdle(page);
        ++reclaimed;
        ++impl_->reclaimCount;
    }
    return reclaimed;
}

bool P2GeometryPagePool::DestroyTargetLogical(u64 resourceId, u32 resourceGeneration,
                                              TargetDeferral& outDeferral) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    outDeferral = {};
    impl_->deadTargets.emplace_back(resourceId, resourceGeneration);

    u64 lastTicket = 0;
    for (const auto& request : impl_->requests) {
        if (request.cancelled || !request.submitted) {
            continue;
        }
        if (request.resourceId == resourceId &&
            request.resourceGeneration == resourceGeneration) {
            for (const auto& batch : impl_->batches) {
                if (batch.submitted && batch.submitTicket != 0 &&
                    std::find(batch.requestIds.begin(), batch.requestIds.end(), request.id) !=
                        batch.requestIds.end()) {
                    lastTicket = std::max(lastTicket, batch.submitTicket);
                }
            }
        }
    }

    TargetDeferral deferral{};
    deferral.resourceId = resourceId;
    deferral.resourceGeneration = resourceGeneration;
    deferral.deferUntilTicket = lastTicket;
    deferral.logicallyDestroyed = true;
    impl_->deferredTargets.push_back(deferral);
    outDeferral = deferral;
    return true;
}

u32 P2GeometryPagePool::PumpDeferredTargetRetirements() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const u64 completed =
        std::max(impl_->timeline.Completed(), impl_->provenCompletedTicket);
    u32 count = 0;
    for (auto& deferral : impl_->deferredTargets) {
        if (!deferral.logicallyDestroyed || deferral.deferUntilTicket == 0) {
            continue;
        }
        if (deferral.deferUntilTicket <= completed) {
            deferral.deferUntilTicket = 0;
            ++count;
        }
    }
    return count;
}

void P2GeometryPagePool::InjectLostReceipt(u32 pageId) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->injectLostReceiptPages.push_back(pageId);
}

void P2GeometryPagePool::InjectTimeout(u32 pageId) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->injectTimeoutPages.push_back(pageId);
}

void P2GeometryPagePool::InjectSubmitFailure() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->injectSubmitFailure = true;
}

PoolStats P2GeometryPagePool::Stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    PoolStats stats{};
    stats.bytesCommitted = impl_->bytesCommitted;
    stats.peakBytesCommitted = impl_->peakBytesCommitted;
    stats.reclaimCount = impl_->reclaimCount;
    stats.cancelCount = impl_->cancelCount;
    stats.submitCount = impl_->submitCount;
    for (const auto& page : impl_->pages) {
        if (page.state == PageState::Isolated) {
            ++stats.isolatedPageCount;
        }
    }
    for (const auto& deferral : impl_->deferredTargets) {
        if (deferral.logicallyDestroyed && deferral.deferUntilTicket != 0) {
            ++stats.deferredTargetCount;
        } else if (deferral.logicallyDestroyed && deferral.deferUntilTicket == 0) {
            ++stats.completedRetireCount;
        }
    }
    return stats;
}

u64 P2GeometryPagePool::CompletedTicket() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->timeline.Completed();
}

u64 P2GeometryPagePool::SubmittedTicket() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->timeline.Submitted();
}

PageState P2GeometryPagePool::PageStateOf(u32 pageId) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Page* page = FindPage(impl_->pages, pageId);
    return page ? page->state : PageState::Idle;
}

bool P2GeometryPagePool::RequestCancelled(u32 requestId) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Request* request = FindRequest(impl_->requests, requestId);
    return request && request->cancelled;
}

bool P2GeometryPagePool::QueryRequestSlice(u32 requestId, SliceView& out) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Request* request = FindRequest(impl_->requests, requestId);
    const Page* page = request ? FindPage(impl_->pages, request->pageId) : nullptr;
    if (!request || !page || request->cancelled) {
        out = {};
        return false;
    }
    out.pageId = page->id;
    out.pageGeneration = page->generation;
    out.requestId = request->id;
    out.pageOffset = request->pageOffset;
    out.payloadBytes = request->payloadBytes;
    out.reservedSpan = request->reservedSpan;
    out.valid = true;
    return true;
}

bool P2GeometryPagePool::PeekRequestBytes(u32 requestId, std::vector<u8>& out) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Request* request = FindRequest(impl_->requests, requestId);
    const Page* page = request ? FindPage(impl_->pages, request->pageId) : nullptr;
    if (!request || !page || request->cancelled) {
        return false;
    }
    out.assign(page->storage.begin() + static_cast<size_t>(request->pageOffset),
               page->storage.begin() +
                   static_cast<size_t>(request->pageOffset + request->payloadBytes));
    return true;
}

bool P2GeometryPagePool::PageBufferSnapshot(u32 pageId, std::vector<u8>& out) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const Page* page = FindPage(impl_->pages, pageId);
    if (!page) {
        return false;
    }
    out = page->storage;
    return true;
}

bool P2GeometryPagePool::IsTargetLogicallyDead(u64 resourceId, u32 resourceGeneration) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    for (const auto& entry : impl_->deadTargets) {
        if (entry.first == resourceId && entry.second == resourceGeneration) {
            return true;
        }
    }
    return false;
}

FrameSlotCompletion& P2GeometryPagePool::SlotCompletionForTest() {
    return impl_->slotCompletion;
}

const GraphicsSubmissionTimeline& P2GeometryPagePool::TimelineForTest() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->timeline;
}

} // namespace prism::graphics::rhi::p2_geometry
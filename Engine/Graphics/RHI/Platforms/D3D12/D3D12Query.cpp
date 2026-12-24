#include "D3D12Query.h"

#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

#include "Engine/Common/CoreLogStream.h"
#include <cstring>

namespace prism::graphics::rhi::d3d12 {

D3D12QueryPool::~D3D12QueryPool() {
    Shutdown();
}

D3D12QueryPool::D3D12QueryPool(D3D12QueryPool&& other) noexcept
    : queryHeap_(std::move(other.queryHeap_)),
      readbackBuffer_(std::move(other.readbackBuffer_)),
      mappedReadback_(other.mappedReadback_),
      type_(other.type_),
      tracker_(std::move(other.tracker_)) {
    other.mappedReadback_ = nullptr;
}

D3D12QueryPool& D3D12QueryPool::operator=(D3D12QueryPool&& other) noexcept {
    if (this != &other) {
        Shutdown();
        queryHeap_ = std::move(other.queryHeap_);
        readbackBuffer_ = std::move(other.readbackBuffer_);
        mappedReadback_ = other.mappedReadback_;
        type_ = other.type_;
        tracker_ = std::move(other.tracker_);
        other.mappedReadback_ = nullptr;
    }
    return *this;
}

bool D3D12QueryPool::Initialize(ID3D12Device* device, QueryType type, u32 count, u64 queueFrequencyHz) {
    Shutdown();
    if (!device || count == 0) return false;

    type_ = type;
    D3D12_QUERY_HEAP_DESC heapDesc{};
    heapDesc.Count = count;
    heapDesc.NodeMask = 0;
    switch (type) {
        case QueryType::Timestamp:
            heapDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
            break;
        case QueryType::Occlusion:
            heapDesc.Type = D3D12_QUERY_HEAP_TYPE_OCCLUSION;
            break;
        default:
            PRIMAL_LOG_STREAM(Warn, "RHI")
                << "[D3D12QueryPool] unsupported query type=" << static_cast<int>(type) << std::endl;
            return false;
    }

    if (FAILED(device->CreateQueryHeap(&heapDesc, IID_PPV_ARGS(&queryHeap_)))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12QueryPool] CreateQueryHeap failed" << std::endl;
        return false;
    }

    D3D12_HEAP_PROPERTIES rbHeap{};
    rbHeap.Type = D3D12_HEAP_TYPE_READBACK;
    rbHeap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    rbHeap.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    rbHeap.CreationNodeMask = 1;
    rbHeap.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC rbDesc{};
    rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rbDesc.Alignment = 0;
    rbDesc.Width = static_cast<UINT64>(count) * sizeof(u64);
    rbDesc.Height = 1;
    rbDesc.DepthOrArraySize = 1;
    rbDesc.MipLevels = 1;
    rbDesc.Format = DXGI_FORMAT_UNKNOWN;
    rbDesc.SampleDesc.Count = 1;
    rbDesc.SampleDesc.Quality = 0;
    rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rbDesc.Flags = D3D12_RESOURCE_FLAG_NONE;

    if (FAILED(device->CreateCommittedResource(
            &rbHeap, D3D12_HEAP_FLAG_NONE, &rbDesc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
            IID_PPV_ARGS(&readbackBuffer_)))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12QueryPool] CreateCommittedResource(readback) failed" << std::endl;
        queryHeap_.Reset();
        return false;
    }

    void* ptr = nullptr;
    D3D12_RANGE readRange{0, static_cast<SIZE_T>(count * sizeof(u64))};
    if (FAILED(readbackBuffer_->Map(0, &readRange, &ptr)) || !ptr) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12QueryPool] readback Map failed" << std::endl;
        readbackBuffer_.Reset();
        queryHeap_.Reset();
        return false;
    }
    mappedReadback_ = static_cast<const u64*>(ptr);
    tracker_.ResetPool(count, queueFrequencyHz);
    return true;
}

void D3D12QueryPool::Shutdown() {
    if (readbackBuffer_ && mappedReadback_) {
        D3D12_RANGE written{0, 0};
        readbackBuffer_->Unmap(0, &written);
        mappedReadback_ = nullptr;
    }
    readbackBuffer_.Reset();
    queryHeap_.Reset();
    tracker_.ResetPool(0, 0);
}

void D3D12QueryPool::ResetRange(u32 firstQuery, u32 queryCount) {
    tracker_.ResetRange(firstQuery, queryCount);
}

bool D3D12QueryPool::RecordTimestamp(ID3D12GraphicsCommandList* cmdList, u32 queryIndex) {
    if (!cmdList || !queryHeap_ || type_ != QueryType::Timestamp) return false;
    if (!tracker_.RecordWrite(queryIndex)) return false;
    cmdList->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, queryIndex);
    return true;
}

bool D3D12QueryPool::ResolvePending(ID3D12GraphicsCommandList* cmdList, u64 frameId, u64 fenceTarget) {
    if (!cmdList || !queryHeap_ || !readbackBuffer_) return false;
    u32 first = 0, count = 0;
    if (!tracker_.ComputePendingResolveRange(first, count)) return false;

    const D3D12_QUERY_TYPE qt = (type_ == QueryType::Timestamp)
                                    ? D3D12_QUERY_TYPE_TIMESTAMP
                                    : D3D12_QUERY_TYPE_OCCLUSION;
    u32 cursor = first;
    u32 begin = 0;
    u32 length = 0;
    while (tracker_.FindPendingResolveRange(cursor, begin, length)) {
        cmdList->ResolveQueryData(
            queryHeap_.Get(), qt, begin, length,
            readbackBuffer_.Get(), static_cast<UINT64>(begin) * sizeof(u64));
        cursor = begin + length;
    }
    return tracker_.MarkResolved(first, count, frameId, fenceTarget);
}

void D3D12QueryPool::UpdateResolvedSubmission(u64 frameId, u64 fenceTarget) {
    const auto& last = tracker_.LastResolve();
    if (last.resolved) {
        tracker_.MarkResolved(last.firstQuery, last.queryCount, frameId, fenceTarget);
    }
}

bool D3D12QueryPool::GetResults(u32 firstQuery, u32 queryCount, void* data, size_t stride,
                                u64 completedFenceValue, u64 expectedFrameId) const {
    if (!data || !mappedReadback_ || stride < sizeof(u64)) return false;
    const D3D12TimestampStatus st = tracker_.ValidateReadback(
        firstQuery, queryCount, expectedFrameId, completedFenceValue);
    if (st != D3D12TimestampStatus::Valid) {
        return false;
    }

    if (stride == sizeof(u64)) {
        std::memcpy(data, mappedReadback_ + firstQuery, static_cast<size_t>(queryCount) * sizeof(u64));
    } else {
        u8* dst = static_cast<u8*>(data);
        for (u32 i = 0; i < queryCount; ++i) {
            std::memcpy(dst, mappedReadback_ + firstQuery + i, sizeof(u64));
            dst += stride;
        }
    }
    return true;
}

} // namespace prism::graphics::rhi::d3d12

#endif // _WIN32 && ENABLE_D3D12

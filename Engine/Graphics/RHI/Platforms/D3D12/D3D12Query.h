#pragma once

#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d12.h>
#include <wrl/client.h>

#include "../../Core/RHITypes.h"
#include "D3D12TimestampLogic.h"

namespace prism::graphics::rhi::d3d12 {

/// Windows D3D12 查询池（Timestamp / Occlusion），封装 ID3D12QueryHeap +
/// D3D12_HEAP_TYPE_READBACK 缓冲，并复用平台中立的 D3D12TimestampTracker 做
/// resolve 区间、队列频率、fence 完成与原帧关联校验。
class D3D12QueryPool {
public:
    D3D12QueryPool() = default;
    ~D3D12QueryPool();

    D3D12QueryPool(const D3D12QueryPool&) = delete;
    D3D12QueryPool& operator=(const D3D12QueryPool&) = delete;
    D3D12QueryPool(D3D12QueryPool&& other) noexcept;
    D3D12QueryPool& operator=(D3D12QueryPool&& other) noexcept;

    bool Initialize(ID3D12Device* device, QueryType type, u32 count, u64 queueFrequencyHz);
    void Shutdown();

    void ResetRange(u32 firstQuery, u32 queryCount);
    bool RecordTimestamp(ID3D12GraphicsCommandList* cmdList, u32 queryIndex);
    bool ResolvePending(ID3D12GraphicsCommandList* cmdList, u64 frameId, u64 fenceTarget);
    void UpdateResolvedSubmission(u64 frameId, u64 fenceTarget);

    bool GetResults(u32 firstQuery, u32 queryCount, void* data, size_t stride,
                    u64 completedFenceValue, u64 expectedFrameId = 0) const;

    QueryType GetType() const { return type_; }
    u32 GetCount() const { return tracker_.Capacity(); }
    u64 GetQueueFrequencyHz() const { return tracker_.QueueFrequencyHz(); }
    const D3D12TimestampTracker& Tracker() const { return tracker_; }

private:
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> queryHeap_;
    Microsoft::WRL::ComPtr<ID3D12Resource> readbackBuffer_;
    const u64* mappedReadback_ = nullptr;
    QueryType type_ = QueryType::Timestamp;
    D3D12TimestampTracker tracker_;
};

} // namespace prism::graphics::rhi::d3d12

#endif // _WIN32 && ENABLE_D3D12

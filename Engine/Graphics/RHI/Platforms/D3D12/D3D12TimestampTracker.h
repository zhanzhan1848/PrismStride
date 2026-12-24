#pragma once

#include "Engine/Common/CommonHeaders.h"

#include <cstdint>

namespace prism::graphics::rhi::d3d12 {

enum class TimestampReadbackStatus : u8 {
    Valid = 0,
    FrameMismatch = 1,
    ResolveIncomplete = 2,
    FenceNotCompleted = 3,
    InvalidFrequency = 4,
    InvalidSample = 5
};

struct TimestampReadbackResult {
    TimestampReadbackStatus status = TimestampReadbackStatus::InvalidSample;
    u64 frameIndex = 0;
    primal::utl::vector<double> passDurationsMs;
};

/// Platform-neutral state machine for D3D12 timestamp query heap lifecycle:
/// BeginFrame -> BeginRange/EndRange -> MarkResolved -> ReadbackAfterFence.
/// Validates cross-frame mismatch, queue frequency, resolve completion, and fence completion.
class D3D12TimestampTracker {
public:
    explicit D3D12TimestampTracker(u32 maxPairsPerFrame = 64)
        : maxPairsPerFrame_(maxPairsPerFrame) {}

    bool BeginFrame(u64 frameIndex, u64 fenceTarget) {
        activeFrameIndex_ = frameIndex;
        fenceTarget_ = fenceTarget;
        resolved_ = false;
        openRangeCount_ = 0;
        rangeCount_ = 0;
        return true;
    }

    int BeginRange(const char* /*name*/) {
        if (rangeCount_ >= maxPairsPerFrame_) return -1;
        const int idx = static_cast<int>(rangeCount_++);
        openRangeCount_++;
        return idx;
    }

    bool EndRange(int rangeIndex) {
        if (rangeIndex < 0 || static_cast<u32>(rangeIndex) >= rangeCount_ || openRangeCount_ == 0) {
            return false;
        }
        openRangeCount_--;
        return true;
    }

    bool MarkResolved(u64 frameIndex) {
        if (frameIndex != activeFrameIndex_ || openRangeCount_ != 0) {
            return false;
        }
        resolved_ = true;
        return true;
    }

    TimestampReadbackResult ReadbackAfterFence(u64 frameIndex,
                                               u64 completedFence,
                                               u64 queueFreqHz,
                                               const u64* rawTicks,
                                               u32 tickCount) const {
        TimestampReadbackResult out{};
        out.frameIndex = frameIndex;

        if (frameIndex != activeFrameIndex_) {
            out.status = TimestampReadbackStatus::FrameMismatch;
            return out;
        }
        if (!resolved_) {
            out.status = TimestampReadbackStatus::ResolveIncomplete;
            return out;
        }
        if (completedFence < fenceTarget_) {
            out.status = TimestampReadbackStatus::FenceNotCompleted;
            return out;
        }
        if (queueFreqHz == 0) {
            out.status = TimestampReadbackStatus::InvalidFrequency;
            return out;
        }
        if (!rawTicks || tickCount < rangeCount_ * 2) {
            out.status = TimestampReadbackStatus::InvalidSample;
            return out;
        }

        const double ticksToMs = 1000.0 / static_cast<double>(queueFreqHz);
        for (u32 i = 0; i < rangeCount_; ++i) {
            const u64 startTick = rawTicks[i * 2];
            const u64 endTick = rawTicks[i * 2 + 1];
            if (endTick < startTick) {
                out.status = TimestampReadbackStatus::InvalidSample;
                out.passDurationsMs.clear();
                return out;
            }
            out.passDurationsMs.push_back(static_cast<double>(endTick - startTick) * ticksToMs);
        }

        out.status = TimestampReadbackStatus::Valid;
        return out;
    }

    u32 GetRangeCount() const { return rangeCount_; }
    u32 GetMaxPairsPerFrame() const { return maxPairsPerFrame_; }

private:
    u32 maxPairsPerFrame_ = 64;
    u64 activeFrameIndex_ = 0;
    u64 fenceTarget_ = 0;
    u32 rangeCount_ = 0;
    u32 openRangeCount_ = 0;
    bool resolved_ = false;
};

} // namespace prism::graphics::rhi::d3d12

#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12
#include <d3d12.h>
#include <wrl/client.h>

namespace prism::graphics::rhi::d3d12 {

/// Native D3D12 timestamp query heap + readback buffer bound to a command queue.
class D3D12TimestampQueryHeap {
public:
    bool Initialize(ID3D12Device* device, ID3D12CommandQueue* queue, u32 maxPairsPerFrame = 64) {
        if (!device || !queue || maxPairsPerFrame == 0) return false;
        tracker_ = D3D12TimestampTracker(maxPairsPerFrame);
        if (FAILED(queue->GetTimestampFrequency(&queueFreqHz_)) || queueFreqHz_ == 0) {
            queueFreqHz_ = 0;
            return false;
        }

        D3D12_QUERY_HEAP_DESC heapDesc{};
        heapDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        heapDesc.Count = maxPairsPerFrame * 2;
        if (FAILED(device->CreateQueryHeap(&heapDesc, IID_PPV_ARGS(&queryHeap_)))) {
            return false;
        }

        D3D12_HEAP_PROPERTIES readbackProps{};
        readbackProps.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC bufDesc{};
        bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bufDesc.Width = static_cast<UINT64>(heapDesc.Count) * sizeof(u64);
        bufDesc.Height = 1;
        bufDesc.DepthOrArraySize = 1;
        bufDesc.MipLevels = 1;
        bufDesc.SampleDesc.Count = 1;
        bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

        return SUCCEEDED(device->CreateCommittedResource(
            &readbackProps, D3D12_HEAP_FLAG_NONE, &bufDesc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readbackBuffer_)));
    }

    int BeginRange(ID3D12GraphicsCommandList* cmdList, const char* name) {
        if (!cmdList || !queryHeap_) return -1;
        const int idx = tracker_.BeginRange(name);
        if (idx >= 0) {
            cmdList->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, static_cast<UINT>(idx * 2));
        }
        return idx;
    }

    bool EndRange(ID3D12GraphicsCommandList* cmdList, int rangeIndex) {
        if (!cmdList || !queryHeap_ || !tracker_.EndRange(rangeIndex)) return false;
        cmdList->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, static_cast<UINT>(rangeIndex * 2 + 1));
        return true;
    }

    bool Resolve(ID3D12GraphicsCommandList* cmdList, u64 frameIndex) {
        if (!cmdList || !queryHeap_ || !readbackBuffer_) return false;
        const UINT count = tracker_.GetRangeCount() * 2;
        if (count > 0) {
            cmdList->ResolveQueryData(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, count, readbackBuffer_.Get(), 0);
        }
        return tracker_.MarkResolved(frameIndex);
    }

    TimestampReadbackResult ReadbackAfterFence(u64 frameIndex, u64 completedFence) {
        TimestampReadbackResult res{};
        if (!readbackBuffer_) return res;
        void* mapped = nullptr;
        D3D12_RANGE range{0, static_cast<SIZE_T>(tracker_.GetRangeCount()) * 2 * sizeof(u64)};
        if (FAILED(readbackBuffer_->Map(0, &range, &mapped))) {
            return res;
        }
        res = tracker_.ReadbackAfterFence(frameIndex, completedFence, queueFreqHz_,
                                          static_cast<const u64*>(mapped), tracker_.GetRangeCount() * 2);
        D3D12_RANGE emptyWrite{0, 0};
        readbackBuffer_->Unmap(0, &emptyWrite);
        return res;
    }

    D3D12TimestampTracker& Tracker() { return tracker_; }

private:
    D3D12TimestampTracker tracker_;
    u64 queueFreqHz_ = 0;
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> queryHeap_;
    Microsoft::WRL::ComPtr<ID3D12Resource> readbackBuffer_;
};

} // namespace prism::graphics::rhi::d3d12
#endif

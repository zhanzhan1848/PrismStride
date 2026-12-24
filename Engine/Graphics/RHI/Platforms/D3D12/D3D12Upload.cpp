// Windows-only: requires ENABLE_D3D12 (_WIN32)
//
// D3D12Upload.cpp — 帧槽 UPLOAD staging 环实现（M1 F1-2）。
#include "D3D12Upload.h"

#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

#include "D3D12Device.h"
#include "D3D12Fence.h"
#include "D3D12StateTracker.h"

#include "Engine/Common/CoreLogStream.h"

#include <cstdlib>
#include <utility>

namespace prism::graphics::rhi::d3d12 {

namespace {
// R20-B 诊断埋点总门（对齐 PRIMAL_D3D12_WARP/GBV 的 env 惯例）：
// PRIMAL_D3D12_UPLOAD_TRACE=1 时输出上传环 fence/槽位/字节数 Info 日志；
// 默认关闭 = 零日志零额外 API 调用（仅本函数一次 getenv）。
bool UploadTraceEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("PRIMAL_D3D12_UPLOAD_TRACE");
        return v && v[0] == '1';
    }();
    return enabled;
}
} // namespace

D3D12UploadRing::~D3D12UploadRing() { Shutdown(); }

// ============================================================================
// upload heap 区域布局（Footprint / RowPitch 计算）
// ============================================================================

D3D12UploadRing::TextureUploadLayout D3D12UploadRing::ComputeRegionLayout(
        u32 dxgiFormat, u32 bytesPerPixel, u32 width, u32 height, u32 depth,
        u64 baseOffset) {
    TextureUploadLayout out{};
    if (width == 0 || height == 0 || depth == 0 || bytesPerPixel == 0) return out;
    const u64 rowBytes = u64(width) * bytesPerPixel;
    const u64 rowPitch = (rowBytes + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1)
                         & ~u64(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1);  // 256 对齐
    // baseOffset 直接成为 footprint.Offset——必须是 512
    // （D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT）倍数；环内纹理 staging 分配
    // 以 TEXTURE_STAGING_ALIGNMENT 对齐保证（QueueCopyTexture 会用实际
    // alloc.offset 覆写，同样满足）。
    out.footprint.Offset = baseOffset;
    out.footprint.Footprint.Format = static_cast<DXGI_FORMAT>(dxgiFormat);
    out.footprint.Footprint.Width = width;
    out.footprint.Footprint.Height = height;
    out.footprint.Footprint.Depth = depth;
    out.footprint.Footprint.RowPitch = static_cast<UINT>(rowPitch);
    // 末行不 pad；每层末行后的 padding 属下一层首行（标准 footprint 尺寸公式）。
    const u64 lastRowSize = rowBytes;
    out.totalBytes = depth > 0
        ? u64(depth - 1) * rowPitch * height + (height - 1) * rowPitch + lastRowSize
        : 0;
    out.rowPitch = rowPitch;
    return out;
}

// ============================================================================
// 生命周期
// ============================================================================

void D3D12UploadRing::Initialize(D3D12Device* device, u64 poolSize) {
    device_ = device;
    D3D12MA::Allocator* allocator = device->GetD3D12MAAllocator();
    ID3D12Device* native = device->GetNativeDevice();
    if (!allocator || !native) return;

    for (u32 i = 0; i < FRAME_SLOTS; ++i) {
        FramePool& pool = pools_[i];
        pool.capacity = poolSize;

        D3D12MA::ALLOCATION_DESC allocDesc{};
        allocDesc.HeapType = D3D12_HEAP_TYPE_UPLOAD;

        D3D12_RESOURCE_DESC resDesc{};
        resDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        resDesc.Alignment = 0;
        resDesc.Width = poolSize;
        resDesc.Height = 1;
        resDesc.DepthOrArraySize = 1;
        resDesc.MipLevels = 1;
        resDesc.Format = DXGI_FORMAT_UNKNOWN;
        resDesc.SampleDesc.Count = 1;
        resDesc.SampleDesc.Quality = 0;
        resDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        resDesc.Flags = D3D12_RESOURCE_FLAG_NONE;

        // UPLOAD heap buffer 规定初始态 GENERIC_READ；该状态含 COPY_SOURCE 位，
        // 因此 staging 源永远无需 barrier。
        // 注意 D3D12MA v3.0.1 参数序：ppAllocation 在 riidResource/ppvResource 之前。
        Microsoft::WRL::ComPtr<ID3D12Resource> resource;
        HRESULT hr = allocator->CreateResource(
            &allocDesc, &resDesc, D3D12_RESOURCE_STATE_GENERIC_READ,
            nullptr, &pool.allocation, IID_PPV_ARGS(&resource));
        if (SUCCEEDED(hr)) pool.buffer = resource.Detach();
        if (FAILED(hr) || !pool.buffer) {
            PRIMAL_LOG_STREAM(Error, "RHI")
                << "[D3D12Upload] staging pool " << i << " allocation failed hr=0x"
                << std::hex << static_cast<unsigned long>(hr) << std::dec << std::endl;
            pool.buffer = nullptr;
            pool.allocation = nullptr;
            continue;
        }
        // 持久映射（UPLOAD heap 允许，且 M1 上传路径全程 CPU 写 → GPU 拷贝）。
        if (FAILED(pool.buffer->Map(0, nullptr, &pool.mappedPtr))) {
            PRIMAL_LOG_STREAM(Error, "RHI")
                << "[D3D12Upload] staging pool " << i << " Map failed" << std::endl;
            pool.buffer->Release();
            pool.buffer = nullptr;
            pool.allocation->Release();
            pool.allocation = nullptr;
            continue;
        }
        pool.offset = 0;
        pool.lastUseTarget = 0;
        pool.pending.clear();
    }
    currentSlot_ = 0;
}

void D3D12UploadRing::Shutdown() {
    failedList_.Reset();
    failedAllocator_.Reset();
    for (u32 i = 0; i < FRAME_SLOTS; ++i) {
        FramePool& pool = pools_[i];
        pool.copyList.Reset();
        pool.copyAllocator.Reset();
        pool.copyTarget = pool.recordedBuffers = pool.encodedEnd = 0;
        if (pool.buffer) pool.buffer->Unmap(0, nullptr);
        // D3D12MA CreateResource 的所有权契约：ppvResource 与 Allocation 各持
        // 一份引用，两者都要 Release（顺序：先资源后 allocation）。
        if (pool.buffer) {
            pool.buffer->Release();
            pool.buffer = nullptr;
        }
        if (pool.allocation) {
            pool.allocation->Release();
            pool.allocation = nullptr;
        }
        pool.mappedPtr = nullptr;
        pool.offset = 0;
        pool.capacity = 0;
        pool.lastUseTarget = 0;
        pool.pending.clear();
        pool.oversizedStaging.clear();
    }
    device_ = nullptr;
    order_ = {};
    failed_ = false;
}

// ============================================================================
// 帧槽轮转（fence 完成值复用判定）
// ============================================================================

u64 D3D12UploadRing::NextFrameGuard() const {
    const auto& pool = pools_[NextSlot()];
    if (failed_ || pools_[currentSlot_].recordedBuffers || pool.recordedBuffers) return UINT64_MAX;
    return device_ && pool.buffer && pool.mappedPtr ? pool.lastUseTarget : UINT64_MAX;
}

void D3D12UploadRing::AdvanceAfterWait() {
    currentSlot_ = NextSlot();
    auto& pool = pools_[currentSlot_];
    pool.encodedEnd = 0;
    // Do not overwrite a texture transfer deferred to the next Begin.
    if (pool.pending.empty()) {
        pool.offset = 0;
        pool.oversizedStaging.clear();
    }
}

D3D12UploadRing::Allocation D3D12UploadRing::Allocate(u64 size, u64 alignment) {
    Allocation out{};
    FramePool& pool = pools_[currentSlot_];
    if (failed_ || !pool.buffer || !pool.mappedPtr || size == 0) {
        out.overflow = true;
        return out;
    }
    if (size > pool.capacity) {
        // A large asset keeps its GPU-local destination. Only its staging
        // allocation is dedicated, and it follows the current slot's fence.
        auto desc = pool.buffer->GetDesc();
        desc.Width = size;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_UPLOAD;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        const D3D12_RANGE noReads{0, 0};
        if (FAILED(device_->GetNativeDevice()->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE,
                &desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&out.dedicated))) ||
            FAILED(out.dedicated->Map(0, &noReads, &out.cpuPtr))) {
            out.overflow = true;
            return out;
        }
        out.stagingResource = out.dedicated.Get();
        return out;
    }
    const u64 align = alignment > 1 ? alignment : 1;
    u64 bump = (pool.offset + align - 1) & ~(align - 1);
    if (bump < pool.offset || bump > pool.capacity || size > pool.capacity - bump) {
        // R20-B 埋点：overflow 细节（请求量 vs 剩余量）——加载期 bump 累积
        // 卡死链（FlushBlocking 归零修复前）在此显形：重试仍 overflow 即
        // 该链特征（正常重试在归零后必然成功，单笔 > 容量除外）。
        if (UploadTraceEnabled()) {
            PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
                << "[D3D12Upload] Allocate overflow: slot=" << currentSlot_
                << " request=" << size << " align=" << align
                << " bump=" << bump << " capacity=" << pool.capacity
                << " (free=" << (pool.capacity > bump ? pool.capacity - bump : 0)
                << ", pending=" << pool.pending.size() << ")" << std::endl;
        }
        out.overflow = true;  // 调用方约定：FlushBlocking 后重试一次
        return out;
    }
    pool.offset = bump + size;
    out.cpuPtr = static_cast<u8*>(pool.mappedPtr) + bump;
    out.stagingResource = pool.buffer;
    out.offset = bump;
    out.overflow = false;
    return out;
}

// ============================================================================
// 挂起拷贝队列
// ============================================================================

bool D3D12UploadRing::RecordBufferCopy(const Allocation& alloc, ID3D12Resource* dst,
                                       u64 dstOffset, u64 size) {
    auto& pool = pools_[currentSlot_];
    if (failed_ || !device_ || !dst || !size || alloc.overflow || !pool.buffer ||
        alloc.stagingResource != pool.buffer || alloc.offset > pool.offset || size > pool.offset - alloc.offset)
        return false;
    if (!pool.recordedBuffers) {
        auto* native = device_->GetNativeDevice();
        if (!native) return false;
        if (!pool.copyAllocator && FAILED(native->CreateCommandAllocator(
                D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&pool.copyAllocator)))) return false;
        if (!pool.copyList) {
            if (FAILED(native->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                    pool.copyAllocator.Get(), nullptr, IID_PPV_ARGS(&pool.copyList)))) return false;
        } else {
            // Multiple submissions in the same frame reuse this list only
            // after the earlier copy, independent of the graphics fence.
            auto& fence = device_->GetFencePool();
            if (!pool.copyTarget || !fence.Wait(pool.copyTarget, 10000) ||
                FAILED(pool.copyAllocator->Reset()) ||
                FAILED(pool.copyList->Reset(pool.copyAllocator.Get(), nullptr))) {
                PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] buffer list reuse failed";
                return false;
            }
        }
    }
    pool.copyList->CopyBufferRegion(dst, dstOffset, pool.buffer, alloc.offset, size);
    order_.Record();
    ++pool.recordedBuffers;
    return true;
}

void D3D12UploadRing::AbandonRecording(const BufferUploadOrder::Recording& recording) {
    // A batch may contain writes made by nested recorders. Never replay a
    // canceled list's targets, nor silently drop only part of a shared batch.
    if (order_.HasUnsubmitted(recording)) {
        failed_ = true;
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] canceled recording with pending buffer data";
    }
}

bool D3D12UploadRing::SubmitRecordedBuffers() {
    auto& pool = pools_[currentSlot_];
    if (failed_) return false;
    if (!pool.recordedBuffers) return true;
    auto* queue = device_->GetGraphicsQueue();
    if (!queue || FAILED(pool.copyList->Close())) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] buffer list close failed";
        failed_ = true;
        return false;
    }
    auto& fence = device_->GetFencePool();
    pool.copyTarget = pool.lastUseTarget = fence.NextTarget();
    ID3D12CommandList* lists[] = {pool.copyList.Get()};
    // A distinct execute is required for buffer COPY_DEST to decay to
    // COMMON. Both executes are ordered on the same DIRECT queue.
    queue->ExecuteCommandLists(1, lists);
    if (!fence.Signal(queue, pool.copyTarget)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] buffer signal failed";
        failed_ = true;
        return false;
    }
    if (UploadTraceEnabled()) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12Upload] before-consumer slot=" << currentSlot_
            << " copies=" << pool.recordedBuffers << " target=" << pool.copyTarget << std::endl;
    }
    order_.Submitted();
    pool.recordedBuffers = 0;
    return true;
}

void D3D12UploadRing::QueueCopyBuffer(const Allocation& alloc, ID3D12Resource* dst,
                                      u64 dstOffset, u64 size) {
    if (alloc.overflow || !alloc.stagingResource || !dst || size == 0) return;
    FramePool& pool = pools_[currentSlot_];
    if (alloc.dedicated) alloc.dedicated->Unmap(0, nullptr);
    PendingCopy copy{};
    copy.srcStaging = alloc.stagingResource;
    copy.srcOffset = alloc.offset;
    copy.dedicated = alloc.dedicated;
    copy.isTexture = false;
    copy.dstBuffer = dst;
    copy.dstBufferOffset = dstOffset;
    copy.size = size;
    pool.pending.push_back(copy);
}

void D3D12UploadRing::QueueCopyTexture(const Allocation& alloc,
                                       ID3D12Resource* dstTexture, u64 textureId,
                                       u32 subresource,
                                       const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& layout,
                                       u32 offsetX, u32 offsetY, u32 offsetZ,
                                       u32 width, u32 height, u32 depth,
                                       ResourceState backState) {
    if (alloc.overflow || !alloc.stagingResource || !dstTexture) return;
    FramePool& pool = pools_[currentSlot_];
    if (alloc.dedicated) alloc.dedicated->Unmap(0, nullptr);

    PendingCopy copy{};
    copy.srcStaging = alloc.stagingResource;
    copy.srcOffset = alloc.offset;
    copy.dedicated = alloc.dedicated;
    copy.isTexture = true;
    copy.dstTexture = dstTexture;
    copy.textureId = textureId;
    copy.footprint = layout;
    copy.footprint.Offset = alloc.offset;  // 调用方预算时已带；此处确保一致
    copy.subresource = subresource;
    copy.copyX = offsetX;
    copy.copyY = offsetY;
    copy.copyZ = offsetZ;
    copy.copyW = width;
    copy.copyH = height;
    copy.copyD = depth;
    copy.backState = backState;
    pool.pending.push_back(copy);
}

// ============================================================================
// 编码（StateTracker 集成）
// ============================================================================

void D3D12UploadRing::EncodePoolCopies(ID3D12GraphicsCommandList* cmd, FramePool& pool) {
    if (!device_ || !cmd || pool.pending.empty()) return;

    for (PendingCopy& copy : pool.pending) {
        if (copy.dedicated) pool.oversizedStaging.push_back(std::move(copy.dedicated));
        if (copy.isTexture) {
            // 纹理目标：显式 transition → COPY_DEST（写类目标，promotion 不覆盖
            // 纹理）→ CopyTextureRegion（upload heap placed footprint 源）→
            // transition → backState。全部经 M0 StateTracker 产出 op 列表，
            // 同一批 op 一次 ResourceBarrier 下发（与 CommandBuffer 层同构）。
            D3D12SubresourceKey key{};
            key.resource = copy.textureId;
            key.subresource = copy.subresource;
            key.isTexture = true;

            D3D12Device& dev = *device_;
            utl::vector<D3D12ResourceBarrierOp> ops =
                dev.GetStateTracker().Transition(key, ResourceState::CopyDest);
            for (const D3D12ResourceBarrierOp& op : ops) {
                if (op.kind != D3D12ResourceBarrierOp::Kind::Transition) continue;
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
                barrier.Transition.pResource = copy.dstTexture;
                barrier.Transition.StateBefore = static_cast<D3D12_RESOURCE_STATES>(op.stateBefore);
                barrier.Transition.StateAfter = static_cast<D3D12_RESOURCE_STATES>(op.stateAfter);
                barrier.Transition.Subresource = op.subresource;
                cmd->ResourceBarrier(1, &barrier);
            }

            D3D12_TEXTURE_COPY_LOCATION src{};
            src.pResource = copy.srcStaging;
            src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            src.PlacedFootprint = copy.footprint;

            D3D12_TEXTURE_COPY_LOCATION dst{};
            dst.pResource = copy.dstTexture;
            dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst.SubresourceIndex = copy.subresource;

            D3D12_BOX box{};
            box.left = copy.copyX;
            box.top = copy.copyY;
            box.front = copy.copyZ;
            box.right = copy.copyX + copy.copyW;
            box.bottom = copy.copyY + copy.copyH;
            box.back = copy.copyZ + copy.copyD;
            cmd->CopyTextureRegion(&dst, copy.copyX, copy.copyY, copy.copyZ, &src, &box);

            ops = dev.GetStateTracker().Transition(key, copy.backState);
            for (const D3D12ResourceBarrierOp& op : ops) {
                if (op.kind != D3D12ResourceBarrierOp::Kind::Transition) continue;
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
                barrier.Transition.pResource = copy.dstTexture;
                barrier.Transition.StateBefore = static_cast<D3D12_RESOURCE_STATES>(op.stateBefore);
                barrier.Transition.StateAfter = static_cast<D3D12_RESOURCE_STATES>(op.stateAfter);
                barrier.Transition.Subresource = op.subresource;
                cmd->ResourceBarrier(1, &barrier);
            }
        } else {
            // buffer 目标：无 barrier——源 UPLOAD heap 恒 GENERIC_READ（含
            // COPY_SOURCE 位），目标 buffer 从 COMMON 提升到 COPY_DEST
            // （buffer 的 COMMON→任意状态提升规则），提交边界自动衰减回 COMMON。
            cmd->CopyBufferRegion(copy.dstBuffer, copy.dstBufferOffset,
                                  copy.srcStaging, copy.srcOffset, copy.size);
        }
    }
    pool.pending.clear();
}

void D3D12UploadRing::EncodePendingCopies(ID3D12GraphicsCommandList* cmd) {
    if (!device_ || !cmd) return;
    auto& pool = pools_[currentSlot_];
    if (!pool.pending.empty()) {
        pool.encodedEnd = pool.offset;
        EncodePoolCopies(cmd, pool);
    }
}

// ============================================================================
// 阻塞 flush（资产加载期；无帧上下文）
// ============================================================================

bool D3D12UploadRing::FlushBlocking() {
    if (!device_) return false;
    FramePool& pool = pools_[currentSlot_];
    if (device_->IsFrameRecording() && !pool.pending.empty()) {
        // Texture state transitions must stay ordered with the graphics
        // recording. A blocking list would also advance its state tracker.
        failed_ = true;
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] mixed texture overflow during recording";
        return false;
    }
    if (!SubmitRecordedBuffers()) return false;
    if (pool.pending.empty()) {
        // Ring pressure during recording. Do not retire a graphics list's
        // encoded texture sources using an unrelated copy completion.
        if (pool.lastUseTarget && !device_->GetFencePool().Wait(pool.lastUseTarget, 10000)) {
            failed_ = true;
            PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] staging reuse wait failed";
            return false;
        }
        pool.offset = pool.encodedEnd;
        return true;
    }

    using Microsoft::WRL::ComPtr;
    ID3D12Device* native = device_->GetNativeDevice();
    ID3D12CommandQueue* queue = device_->GetGraphicsQueue();
    if (!native || !queue || !pool.buffer) return false;

    if (UploadTraceEnabled()) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12Upload] FlushBlocking begin: slot=" << currentSlot_
            << " pending=" << pool.pending.size() << " bumpOffset=" << pool.offset
            << "/" << pool.capacity
            << " lastUseTarget=" << pool.lastUseTarget << std::endl;
    }

    ComPtr<ID3D12CommandAllocator> allocator;
    if (FAILED(native->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                              IID_PPV_ARGS(&allocator)))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] FlushBlocking allocator failed" << std::endl;
        return false;
    }
    ComPtr<ID3D12GraphicsCommandList> list;
    if (FAILED(native->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                         allocator.Get(), nullptr, IID_PPV_ARGS(&list)))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] FlushBlocking list failed" << std::endl;
        return false;
    }
    const auto previouslyEncoded = pool.oversizedStaging.size();
    EncodePoolCopies(list.Get(), pool);
    if (FAILED(list->Close())) {
        failed_ = true;
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] FlushBlocking close failed";
        return false;
    }

    // 提交 + fence 目标值登记（复用判定依据）+ CPU 等待。
    // R20-B 核查结论（十九测黑帧排查）：Signal 用 ID3D12CommandQueue::Signal
    // 在 ExecuteCommandLists 之后入队（GPU 完成本批拷贝才置位，非 CPU 侧
    // fence->Signal 立即置位）；fence 值 u64 全链路无 UINT32 截断；等待为
    // SetEventOnCompletion+WaitForSingleObject 事件等待（非轮询）——语义
    // 正确，硬件深队列下 Wait 返回即证数据已落 GPU。
    D3D12FencePool& fence = device_->GetFencePool();
    const u64 target = fence.NextTarget();
    // R21-B：护栏登记前移到 ECL/Signal 之前——Signal 失败路径此前不登记
    // lastUseTarget 即返回，而本批拷贝已经 ExecuteCommandLists 在飞：下一
    // 次 BeginFrame 以旧（已完成）guard 判定复用并归零 bump → CPU 覆写
    // 在飞 staging。登记后：Signal 失败 = target 永不完成 → BeginFrame
    // 等待超时 → 槽本帧弃用（慢而安全，且 signal failed Error 已在场）。
    pool.lastUseTarget = target;
    ID3D12CommandList* lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, lists);
    if (!fence.Signal(queue, target)) {
        failed_ = true;
        failedAllocator_.Attach(allocator.Detach());
        failedList_.Attach(list.Detach());
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] FlushBlocking signal failed" << std::endl;
        return false;
    }
    if (!fence.Wait(target, 10000)) {
        failed_ = true;
        failedAllocator_.Attach(allocator.Detach());
        failedList_.Attach(list.Detach());
        // R20-B：超时不再静默——数据未确认落 GPU，调用方若继续读/采样
        // 即黑资源；bump 不归零（在飞数据不可覆写），复用判定仍拦在下一次
        // BeginFrame/FlushBlocking。
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Upload] FlushBlocking fence wait TIMEOUT (10000ms, slot="
            << currentSlot_ << ", target=" << target
            << ", completed=" << fence.GetCompletedValue() << ")" << std::endl;
        return false;
    }
    // The blocking copy is complete. Graphics lists encoded from this
    // slot are not necessarily submitted yet, so preserve their prefix.
    if (UploadTraceEnabled()) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12Upload] FlushBlocking done: slot=" << currentSlot_
            << " target=" << target << " completed=" << fence.GetCompletedValue()
            << " bumpOffset " << pool.offset << " -> " << pool.encodedEnd << std::endl;
    }
    pool.offset = pool.encodedEnd;
    pool.oversizedStaging.resize(previouslyEncoded);
    // R17-A：本函数自带一次独立 ExecuteCommandLists 提交——D3D12 的 buffer
    // 衰减发生在每个 ECL 完成边界，tracker 建模须在此同步推进（此前仅设备
    // submitImpl/endFrameImpl 两处调用，环的阻塞 flush 提交被漏掉：经环更新
    // 过的 buffer 在 tracker 里滞留提升态，后续显式转换的 StateBefore 与
    // GPU 已衰减的 COMMON 失配——与设备路径同一分歧族，runbook §26-A）。
    (void)device_->GetStateTracker().OnSubmitBoundary();
    return true;
}

} // namespace prism::graphics::rhi::d3d12

#endif // defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

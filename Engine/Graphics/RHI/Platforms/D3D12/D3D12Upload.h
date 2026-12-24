// Windows-only: requires ENABLE_D3D12 (_WIN32)
//
// D3D12Upload.h — 帧槽 UPLOAD staging 环（M1 F1-2）。
//
// 模式对齐 VulkanStagingAllocator（4 frame ring = MAX_FRAMES_IN_FLIGHT + 1
// 安全余量），差异仅在同构 D3D12 语义：
//   - 每帧槽一个 UPLOAD heap 线性 bump buffer（GENERIC_READ + 持久 Map；
//     UPLOAD heap buffer 的 COMMON 提升规则使其无需任何 barrier 即可作
//     CopyBufferRegion / CopyTextureRegion 的源）。
//   - 设备 TryBeginFrame 在同一 DIRECT 队列上确认描述符与上传槽的
//     fence 目标值后，才允许轮转到下一槽并归零 bump。
//   - Allocate(size, align)：当前槽线性 bump，超大请求使用独立上传缓冲；
//     耗尽返回 overflow=true，调用方 fallback 到 FlushBlocking 后重试。
//   - 录制期间的 DEFAULT 缓冲写入独立 DIRECT 列表，紧挨消费提交前执行。
//     两次 ExecuteCommandLists 之间缓冲衰减回 COMMON，不依赖下一次 Begin。
//     纹理继续沿 StateTracker 的 EncodePendingCopies 路径。
//   - 纹理上传：区域级 upload heap 布局由 ComputeRegionLayout 计算
//     （RowPitch 对齐 D3D12_TEXTURE_DATA_PITCH_ALIGNMENT=256；源 footprint
//     宽 = 区域宽，CopyTextureRegion 的 BOX 选区）；CopyTextureRegion 以
//     PLACED_FOOTPRINT 源执行（Offset 必须 512 对齐——纹理 staging 分配
//     用 TEXTURE_STAGING_ALIGNMENT，见常量处注释）；目标纹理的
//     →COPY_DEST→回置 状态转换经 M0 D3D12StateTracker（集成点在
//     EncodePendingCopies）。
//   - FlushBlocking()：无帧上下文（资产加载期）的一次性提交 +
//     fence 目标值 CPU 等待。
#pragma once
#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

#include <d3d12.h>
#include <wrl/client.h>
#include <cstdint>
#include <vector>

#include "../../Core/RHITypes.h"
#include "D3D12Abi.h"
#include "D3D12BufferUploadOrder.h"

// D3D12MemAlloc（v3.0.1，include 路径由 Engine/CMakeLists.txt 的
// WIN32+ENABLE_D3D12 分支注入）。
#include "D3D12MemAlloc.h"

namespace prism::graphics::rhi {

class D3D12Device;

namespace d3d12 {

class D3D12FencePool;

class D3D12UploadRing {
public:
    static constexpr u32 FRAME_SLOTS = MAX_FRAMES_IN_FLIGHT + 1;  // 4
    static constexpr u64 DEFAULT_POOL_SIZE = 16ULL * 1024ULL * 1024ULL;  // 16MB/帧槽
    // buffer staging 默认对齐（无 footprint 语义；256 为 RHI 通用下限）。
    static constexpr u64 DEFAULT_ALIGNMENT = 256;
    // 纹理 staging 对齐：PLACED_FOOTPRINT.Offset 必须为
    // D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT=512 的倍数（vendor d3d12.h
    // L1115）；与 RowPitch 的 D3D12_TEXTURE_DATA_PITCH_ALIGNMENT=256 是两个
    // 独立要求——R19-2 前本环默认 256，同帧槽第二个纹理分配落在 256 奇数
    // 倍偏移时 EncodePoolCopies 源 footprint 违例（R18-A §27-A.6-3 登记）。
    static constexpr u64 TEXTURE_STAGING_ALIGNMENT = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    static_assert(TEXTURE_STAGING_ALIGNMENT != 0 &&
                      (TEXTURE_STAGING_ALIGNMENT & (TEXTURE_STAGING_ALIGNMENT - 1)) == 0,
                  "Allocate 的 bump 掩码 ~(align-1) 要求对齐值为 2 的幂");

    struct Allocation {
        void* cpuPtr = nullptr;              ///< 持久映射写入目标
        ID3D12Resource* stagingResource = nullptr;
        u64 offset = 0;
        bool overflow = false;               ///< 容量耗尽：调用方 FlushBlocking + 重试
        Microsoft::WRL::ComPtr<ID3D12Resource> dedicated;
    };

    D3D12UploadRing() = default;
    ~D3D12UploadRing();
    D3D12UploadRing(const D3D12UploadRing&) = delete;
    D3D12UploadRing& operator=(const D3D12UploadRing&) = delete;

    /// upload heap 区域布局（调用方据此 Allocate）：
    /// footprint 按区域宽 × bytesPerPixel 计算（D3D12 允许源 footprint 宽
    /// 小于目标子资源宽——CopyTextureRegion 的 BOX 选区），RowPitch 对齐
    /// D3D12_TEXTURE_DATA_PITCH_ALIGNMENT=256；totalBytes 含行距 padding
    /// （末行不 pad、深度逐层完整 pad）。
    struct TextureUploadLayout {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
        u64 totalBytes = 0;
        u64 rowPitch = 0;
    };
    static TextureUploadLayout ComputeRegionLayout(u32 dxgiFormat, u32 bytesPerPixel,
                                                   u32 width, u32 height, u32 depth,
                                                   u64 baseOffset);

    void Initialize(D3D12Device* device, u64 poolSize = DEFAULT_POOL_SIZE);
    void Shutdown();

    /// 当前帧槽线性分配。
    Allocation Allocate(u64 size, u64 alignment = DEFAULT_ALIGNMENT);

    /// 挂起 buffer→buffer 拷贝（帧首统一编码）。
    void QueueCopyBuffer(const Allocation& alloc, ID3D12Resource* dst, u64 dstOffset,
                         u64 size);

    /// 挂起 buffer→texture 拷贝（单子资源区域）。
    /// layout 由 ComputeRegionLayout 预算（与 alloc 的 offset/size 对应）；
    /// subresource 为 D3D12 线性子资源索引（mip + mipLevels * arraySlice）；
    /// backState 为拷贝完成后纹理的回置状态（通常 ShaderResource）。
    void QueueCopyTexture(const Allocation& alloc, ID3D12Resource* dstTexture,
                          u64 textureId, u32 subresource,
                          const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& layout,
                          u32 offsetX, u32 offsetY, u32 offsetZ,
                          u32 width, u32 height, u32 depth,
                          ResourceState backState);

    /// 帧首把当前槽挂起拷贝编码进命令列表（D3D12CommandBuffer::Begin 调用）。
    void EncodePendingCopies(ID3D12GraphicsCommandList* cmd);

    /// 设备 Submit 时登记：当前槽的分配已被该 fence 目标值消费（复用判定）。
    void OnSubmitConsumed(u64 fenceTarget) {
        pools_[currentSlot_].lastUseTarget = fenceTarget;
    }

    /// 无帧上下文的阻塞 flush（资产加载期）：一次性命令列表 + fence 等待。
    [[nodiscard]] bool FlushBlocking();
    bool Failed() const { return failed_; }

    // Device-level writes are visible to the next DIRECT submission. They do
    // not provide ordering between draws within a single command list.
    [[nodiscard]] bool RecordBufferCopy(const Allocation& alloc, ID3D12Resource* dst,
                                        u64 dstOffset, u64 size);
    [[nodiscard]] bool SubmitRecordedBuffers();
    const BufferUploadOrder& BufferOrder() const { return order_; }
    void AbandonRecording(const BufferUploadOrder::Recording& recording);

    bool HasPendingCopies() const { return TraceSlotPendingCount(currentSlot_) != 0; }
    bool IsInitialized() const { return device_ != nullptr; }

    // --- R21-C FRAME_TRACE 观察器（PRIMAL_D3D12_FRAME_TRACE 埋点读环状态；
    // 纯只读，无行为变化。越界槽返回零值。）---
    u32 TraceCurrentSlot() const { return currentSlot_; }
    u64 TraceSlotOffset(u32 slot) const {
        return slot < FRAME_SLOTS ? pools_[slot].offset : 0;
    }
    u64 TraceSlotCapacity(u32 slot) const {
        return slot < FRAME_SLOTS ? pools_[slot].capacity : 0;
    }
    u64 TraceSlotLastUseTarget(u32 slot) const {
        return slot < FRAME_SLOTS ? pools_[slot].lastUseTarget : 0;
    }
    size_t TraceSlotPendingCount(u32 slot) const {
        return slot < FRAME_SLOTS ? pools_[slot].pending.size() + pools_[slot].recordedBuffers : 0;
    }

private:
    friend class primal::graphics::rhi::D3D12Device;
    u32 NextSlot() const { return (currentSlot_ + 1) % FRAME_SLOTS; }
    u64 NextFrameGuard() const;
    void AdvanceAfterWait();

    struct PendingCopy {
        ID3D12Resource* srcStaging = nullptr;
        u64 srcOffset = 0;
        Microsoft::WRL::ComPtr<ID3D12Resource> dedicated;

        bool isTexture = false;
        // buffer 目标
        ID3D12Resource* dstBuffer = nullptr;
        u64 dstBufferOffset = 0;
        u64 size = 0;
        // texture 目标
        ID3D12Resource* dstTexture = nullptr;
        u64 textureId = 0;  // StateTracker 的 resource id（物理句柄数值）
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
        u32 subresource = 0;
        UINT copyX = 0, copyY = 0, copyZ = 0;
        UINT copyW = 0, copyH = 0, copyD = 0;
        ResourceState backState = ResourceState::ShaderResource;
    };

    struct FramePool {
        ID3D12Resource* buffer = nullptr;      // D3D12MA 分配（Shutdown 统一释放）
        D3D12MA::Allocation* allocation = nullptr;
        void* mappedPtr = nullptr;
        u64 offset = 0;                        // 当前 bump
        u64 capacity = 0;
        u64 lastUseTarget = 0;                 ///< 上次消费提交的 fence 目标值
        std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> oversizedStaging;
        std::vector<PendingCopy> pending;
        // At most one allocator/list per ring slot, created on first use.
        Microsoft::WRL::ComPtr<ID3D12CommandAllocator> copyAllocator;
        Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> copyList;
        u64 copyTarget = 0;
        u64 recordedBuffers = 0;
        // A graphics list may still refer to these texture staging bytes
        // even after a later, independent blocking copy has completed.
        u64 encodedEnd = 0;
    };

    /// 设备侧编码辅助（StateTracker 集成 + 提交）；供 EncodePendingCopies 与
    /// FlushBlocking 复用。
    void EncodePoolCopies(ID3D12GraphicsCommandList* cmd, FramePool& pool);

    // One failure locks the ring. Keep the blocking list and allocator alive
    // through device shutdown if completion could not be established.
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> failedAllocator_;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> failedList_;
    BufferUploadOrder order_;
    bool failed_ = false;
    D3D12Device* device_ = nullptr;   // 非拥有；访问 allocator/fence/tracker
    FramePool pools_[FRAME_SLOTS];
    u32 currentSlot_ = 0;
};

} // namespace prism::graphics::rhi::d3d12
} // namespace prism::graphics::rhi

#endif // defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

/**
 * @file VulkanStagingAllocator.h
 * @brief Per-frame ring-pooled staging allocator for Vulkan
 * @details 4-frame ring of HOST_VISIBLE staging buffers + pending blit queue.
 *          P4c-F4:Allocate + QueueBlit_Buffer/QueueBlit_Texture +
 *          EncodePendingBlits + FlushBlocking 全量落地(对齐 MetalStagingAllocator)。
 *
 * 模式镜像 MetalStagingAllocator:
 *   - 4 frame pools (MAX_FRAMES_IN_FLIGHT=3 + 1 safety margin)
 *   - BeginFrame() 只重用已无待编码、录制中或 GPU 读取的 pool
 *   - Allocate(size) 从当前 frame 的 pool 线性 bump
 *     (pool 耗尽时调用方排干队列，再走一次性上传)
 *   - QueueBlit_Buffer/Texture 记录到 pending 列表
 *   - EncodePendingBlits 在 primary Begin/End 编码:
 *     纹理先 barrier 到 TRANSFER_DST_OPTIMAL → vkCmdCopy* → barrier 回
 *     调用方指定的 backLayout(通常 SHADER_READ_ONLY)
 *   - FlushBlocking() 立即模式:一次性 cmdbuf + queue wait(资产加载期)
 *
 * 同步:排队的上传持有源页，直到对应命令完成。取消录制则重排。
 *
 * @author GameEngine VulkanCPP Team
 * @date 2026-07-26
 */

#pragma once

#include "VulkanCommon.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

#include "../../Core/RHITypes.h"
#include <mutex>
#include <vector>

namespace prism::graphics::rhi {

class VulkanDevice;

class VulkanStagingAllocator {
public:
    static constexpr u32 FRAME_COUNT = MAX_FRAMES_IN_FLIGHT + 1; // 4
    static constexpr u64 DEFAULT_POOL_SIZE = 16ULL * 1024ULL * 1024ULL; // 16MB per frame (64 MiB desktop ceiling)
    static constexpr u64 DISCRETE_6GB_POOL_SIZE = 8ULL * 1024ULL * 1024ULL; // 8MB per frame (32 MiB 6 GB discrete ceiling)
    static constexpr u64 DISCRETE_6GB_VRAM_THRESHOLD = 6656ULL * 1024ULL * 1024ULL; // <= 6.5 GiB discrete GPU

    static constexpr u64 PoolSizeForDevice(bool isDiscreteGpu, u64 deviceLocalHeapBytes) {
        return (isDiscreteGpu && deviceLocalHeapBytes > 0 && deviceLocalHeapBytes <= DISCRETE_6GB_VRAM_THRESHOLD)
            ? DISCRETE_6GB_POOL_SIZE
            : DEFAULT_POOL_SIZE;
    }

    struct Allocation {
        void*     cpuPtr        = nullptr;
        VkBuffer  stagingBuffer = VK_NULL_HANDLE;
        u64       offset        = 0;
        bool      overflow      = false;
        u32       slot          = 0;
    };

    VulkanStagingAllocator() = default;
    ~VulkanStagingAllocator();

    VulkanStagingAllocator(const VulkanStagingAllocator&) = delete;
    VulkanStagingAllocator& operator=(const VulkanStagingAllocator&) = delete;

    /**
     * @brief 初始化 4 frame ring pool。
     * @param device    VkDevice(用于 transient cmdbuf / FlushBlocking)
     * @param allocator VmaAllocator(实际分配 + 子分配)
     * @param queue     graphics queue(FlushBlocking 提交用;不持有)
     * @param queueFamily queue family index(FlushBlocking 的 transient pool)
     * @param poolSize  每 frame pool 字节大小
     */
    void Initialize(VulkanDevice* owner, VkDevice device, VmaAllocator allocator,
                    VkQueue queue = VK_NULL_HANDLE, u32 queueFamily = 0,
                    u64 poolSize = DEFAULT_POOL_SIZE, u32 nonCoherentAtomSize = 256);

    void Shutdown();

    /// BeginFrame:旋转 pool 并归零 bump offset(每帧 BeginFrame 时调用)
    void BeginFrame();

    /**
     * @brief 从当前 frame pool 线性分配 CPU-writable staging
     * @param size      字节
     * @param alignment 字节对齐(默认 256 — buffer-to-texture blit 的最小要求)
     * @return Allocation.cpuPtr 已映射;overflow=true 时调用方需 fallback:
     *         FlushBlocking() 排干已 queue 数据 + 一次性 VMA staging 路径
     *         (bump 空间到 BeginFrame 才回收,此处不重试;Metal 同款约定)
     */
    Allocation Allocate(u64 size, u64 alignment = 256);

    // ========================================================================
    // P4c-F4: pending blit 队列(签名对齐 MetalStagingAllocator,
    // VkBuffer/VkImage 替换 MTL 类型;末尾的 layout/aspect 参数是 Vulkan
    // 特有 — Metal 无显式布局概念)
    // ========================================================================

    /**
     * @brief Queue buffer-to-buffer blit(vkCmdCopyBuffer,Encode 时统一执行)
     */
    void QueueBlit_Buffer(Allocation alloc,
                          VkBuffer dstBuffer, u64 dstOffset, u64 size);

    /**
     * @brief Queue buffer-to-texture blit(vkCmdCopyBufferToImage)
     * @param bytesPerRow   源布局(字节)— 紧密行主序时 0;内部换算为
     *                      VkBufferImageCopy 的 texel 单位 rowLength
     * @param bytesPerImage 源布局(字节)— 2D 单 slice 时 0
     * @param currentLayout queue 时纹理的 tracked layout(Encode 时 → TRANSFER_DST)
     * @param backLayout    Encode 完成后的回置 layout(通常 SHADER_READ_ONLY)
     * @param aspect        DEPTH 格式必须传 VK_IMAGE_ASPECT_DEPTH_BIT
     * @param texelSize     目标格式每 texel 字节数(bytesPerRow 非 0 时必须
     *                      能整除;Vulkan 的 rowLength 单位是 texel)
     * @param texture 资源句柄用于重试时校验代次。直接使用 VkImage 时由调用方管理布局与生命周期。
     */
    void QueueBlit_Texture(Allocation alloc,
                           VkImage dstTexture, u32 mipLevel, u32 slice,
                           u32 originX, u32 originY, u32 originZ,
                           u32 width, u32 height, u32 depth,
                           u32 bytesPerRow, u32 bytesPerImage,
                           VkImageLayout currentLayout,
                           VkImageLayout backLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                           u32 texelSize = 4, ResourceHandle texture = handles::INVALID_RESOURCE);

    /**
     * @brief 阻塞 flush — 无帧上下文(资产加载期)调用
     * @details transient pool + one-shot cmdbuf + vkQueueWaitIdle。
     *          复用当前 frame pool 的分配(等待完成后 pool 数据已 GPU 消费)。
     */
    bool FlushBlocking();

    /// 当前 frame 是否有 pending blit(接线方判断是否需要 Encode)
    bool HasPendingBlits() const;

    bool IsInitialized() const { return device_ != VK_NULL_HANDLE; }
    u64 GetPoolCapacity() const { return poolCapacity_; }
    u64 GetTotalAllocatedBytes() const { return totalAllocatedBytes_; }
    u64 GetHighWaterBytes() const { return highWaterBytes_; }
    u64 GetPhysicalPeakBytes() const;
    u64 GetPhysicalBudgetBytes() const { return physicalBudgetBytes_; }
    u32 GetNonCoherentAtomSize() const { return nonCoherentAtomSize_; }
    u32 GetQuarantinedCount() const;
    u64 GetMaxAvailablePoolSliceBytes() const;
    bool CanAllocateTransientStaging(u64 bytes) const;

    /// Borrow an idle resident frame pool buffer [0, size) (offset == 0) for a
    /// synchronous batch upload without allocating extra transient staging memory.
    bool BorrowIdlePoolSlice(u64 size, VkBuffer& outBuffer, VmaAllocation& outAlloc,
                             void*& outMapped, u32& outPoolIndex);
    /// Borrow a contiguous atom-aligned slice [outOffset, outOffset + size) from
    /// any non-borrowed, non-quarantined resident pool (preferring empty pools,
    /// then disjoint free tail space of partially occupied pools).
    bool BorrowPoolSlice(u64 size, VkBuffer& outBuffer, VmaAllocation& outAlloc,
                         void*& outMapped, u64& outOffset, u32& outPoolIndex);
    /// Release a borrowed pool slice. If completed==false (e.g. wait timeout),
    /// the pool stays locked/quarantined until confirmed device idle.
    void ReleaseIdlePoolSlice(u32 poolIndex, bool completed);

    /// Track transient staging buffers created outside the resident ring so
    /// physicalPeakBytes_ always accounts for resident + live transient bytes.
    void NoteTransientStagingAlloc(u64 bytes);
    void NoteTransientStagingFree(u64 bytes);

    /// Release quarantined resources ONLY after confirmed vkDeviceWaitIdle == VK_SUCCESS.
    bool DrainQuarantinedAfterDeviceIdle();

    struct NonCoherentProbeResult {
        u32 nonCoherentHeapCount = 0;
        u32 memoryTypeIndex = UINT32_MAX;
        VkMemoryPropertyFlags memoryPropertyFlags = 0;
        u64 atomSize = 0;
        u64 payloadBytes = 0;
        bool verified = false;
        bool unavailable = false;
        bool allocationFailed = false;
        bool waitTimedOut = false;
        bool quarantined = false;
    };
    /// Probe the device for HOST_VISIBLE && !HOST_COHERENT memory and verify
    /// explicit atom-aligned vmaFlushAllocation -> GPU copy -> readback.
    /// If wait fails after submit, in-flight resources are quarantined instead of destroyed.
    bool RunNonCoherentFlushProbe(VkPhysicalDevice physicalDevice, NonCoherentProbeResult& out,
                                  bool simulateWaitTimeout = false);

private:
    struct PendingBlit {
        u64       sequence   = 0;
        // Source
        u32       slot       = 0;
        VkBuffer  srcBuffer  = VK_NULL_HANDLE;
        u64       srcOffset  = 0;

        // Destination (one of)
        VkBuffer  dstBuffer  = VK_NULL_HANDLE;
        VkImage   dstTexture = VK_NULL_HANDLE;
        ResourceHandle texture = handles::INVALID_RESOURCE;

        // Buffer blit params
        u64       dstBufferOffset = 0;
        u64       size            = 0;

        // Texture blit params
        u32       mipLevel        = 0;
        u32       slice           = 0;
        u32       originX         = 0;
        u32       originY         = 0;
        u32       originZ         = 0;
        u32       width           = 0;
        u32       height          = 0;
        u32       depth           = 0;
        u32       bytesPerRow     = 0;
        u32       bytesPerImage   = 0;
        u32       texelSize       = 4;
        VkImageLayout currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImageLayout backLayout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkImageAspectFlags aspect   = VK_IMAGE_ASPECT_COLOR_BIT;

        bool      isTexture       = false;
    };

public:
    using BlitBatch = std::vector<PendingBlit>;
    void EncodePendingBlits(VkCommandBuffer cmd, BlitBatch& recorded);
    void FinishBlits(BlitBatch& recorded, bool completed);
    // Takes ownership of the one-shot pool and any transient staging buffer.
    bool SubmitBlocking(VkCommandPool pool, VkCommandBuffer cmd, VkBuffer staging,
                        VmaAllocation allocation, bool useFence, BlitBatch recorded = {});

private:
    struct FramePool {
        VkBuffer        buffer             = VK_NULL_HANDLE;
        VmaAllocation   allocation         = nullptr;
        void*           mappedPtr          = nullptr;
        u64             offset             = 0;       // 当前 bump offset
        u64             borrowedBaseOffset = 0;       // 借用前原始 offset（确认完成后恢复）
        u64             capacity           = 0;
        bool            hostCoherent       = true;
        bool            borrowed           = false;
        bool            quarantined        = false;
        std::vector<std::pair<u64, u64>> dirtyRanges; // [offset, size) CPU writes before blit
        u32             readers            = 0;   // queued, recorded or submitted blits
    };

    struct QuarantinedProbe {
        VkFence fence = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkBuffer stagingBuf = VK_NULL_HANDLE;
        VmaAllocation stagingAlloc = nullptr;
        VkBuffer dstBuf = VK_NULL_HANDLE;
        VmaAllocation dstAlloc = nullptr;
        VkBuffer rbBuf = VK_NULL_HANDLE;
        VmaAllocation rbAlloc = nullptr;
    };

    void FlushDirtyRanges(FramePool& pool) const;
    void DestroyQuarantinedProbesLocked();

    VulkanDevice*  vkDevice_{nullptr};
    VkDevice       device_{VK_NULL_HANDLE};
    VmaAllocator   allocator_{nullptr};
    VkQueue        queue_{VK_NULL_HANDLE};      // FlushBlocking 用(不持有)
    u32            queueFamily_{0};
    u32            nonCoherentAtomSize_{256};
    u64            poolCapacity_{0};
    u64            totalAllocatedBytes_{0};
    u64            physicalBudgetBytes_{0};
    u64            highWaterBytes_{0};
    mutable std::mutex telemetryMutex_;
    u64            transientActiveBytes_{0};
    u64            physicalPeakBytes_{0};
    std::vector<QuarantinedProbe> quarantinedProbes_;
    BlitBatch      pending_;
    u64            nextSequence_ = 0;
    FramePool      pools_[FRAME_COUNT];
    u32            currentFrame_{0};
    bool           initialized_{false};
};

} // namespace prism::graphics::rhi

#endif // ENABLE_VULKAN

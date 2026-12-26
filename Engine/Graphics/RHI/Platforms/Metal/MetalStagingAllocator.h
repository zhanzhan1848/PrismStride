/**
 * @file MetalStagingAllocator.h
 * @brief Per-frame ring-pooled staging allocator for Metal
 * @details Eliminates waitUntilCompleted from MetalBuffer/MetalTexture slow paths
 *          by allocating staging memory from a 4-frame ring pool and encoding
 *          blits into the active frame's command buffer.
 *
 * Lifecycle:
 *   - BeginFrame() rotates pools. Only an unreferenced page can rewind.
 *   - Allocate(size) returns CPU-writable pointer from current frame's pool
 *   - QueueBlit_*() appends to the device queue, including between frames.
 *   - Encoding transfers ownership to a command until cancellation or completion.
 *
 * Synchronization:
 *   - A transfer flush cannot retire a graphics recording. If a page is full,
 *     use a separate upload buffer with the same completion lifetime.
 *
 * Out-of-frame (asset load) callers:
 *   - FlushBlocking() helper allocates staging, queues blit, creates a one-shot
 *     command buffer on the transfer queue, commits and waits
 *   - This preserves legacy semantics for callers without frame context
 */

#pragma once

#include "MetalCommon.h"
#include "../../Core/RHITypes.h"
#include <memory>
#include <vector>

namespace prism::graphics::rhi {

class MetalStagingAllocator {
    struct PendingBlit;
    using Page = std::shared_ptr<MTL::Buffer>;
    Page NewPage(u64 size);
public:
    using Batch = std::vector<PendingBlit>;
    static constexpr u32 FRAME_COUNT = MAX_FRAMES_IN_FLIGHT + 1; // 4
    // 64MB per frame——AI 生成大模型（20 万面蒙皮件）单块顶点上传可达 19.2MB+，
    // 16MB 池直接爆（RegisterMeshResource: CreateFromAsset failed → 实体无几何）。
    // 2026-12-09 16→64MB；代价 ~192MB 常驻共享内存（4 frame pool）。
    static constexpr u64 DEFAULT_POOL_SIZE = 64ULL * 1024ULL * 1024ULL;

    struct Allocation {
        void*        cpuPtr        = nullptr;  // CPU-writable mapped pointer
        Page         stagingBuffer;
        u64          offset        = 0;        // Byte offset within stagingBuffer
        bool         overflow      = false;    // Allocation failed
    };

    MetalStagingAllocator() = default;
    ~MetalStagingAllocator();

    MetalStagingAllocator(const MetalStagingAllocator&) = delete;
    MetalStagingAllocator& operator=(const MetalStagingAllocator&) = delete;

    /**
     * @brief Initialize the per-frame ring pools
     * @param device Metal device (retained)
     * @param transferQueue Transfer queue (used by FlushBlocking; not retained — caller owns)
     * @param poolSize Per-frame pool size in bytes
     */
    void Initialize(MTL::Device* device, MTL::CommandQueue* transferQueue,
                    u64 poolSize = DEFAULT_POOL_SIZE);

    /**
     * @brief Release all per-frame pools
     */
    void Shutdown();

    /**
     * @brief Rotate the bump pool without dropping outstanding uploads.
     */
    void BeginFrame();

    /**
     * @brief Allocate CPU-writable staging memory from the current frame's pool
     * @param size Bytes to allocate
     * @param alignment Byte alignment (default 256 — Metal minimum for buffer-to-texture blit)
     * @return Allocation with cpuPtr + buffer + offset. Failure sets overflow.
     *
     * Caller writes data to cpuPtr, then calls QueueBlit_* to record the GPU copy.
     */
    Allocation Allocate(u64 size, u64 alignment = 256);

    /**
     * @brief Queue a buffer-to-buffer blit to be encoded later via EncodePendingBlits
     */
    void QueueBlit_Buffer(Allocation alloc,
                          MTL::Buffer* dstBuffer, u64 dstOffset, u64 size);

    /**
     * @brief Queue a buffer-to-texture blit to be encoded later via EncodePendingBlits
     * @param bytesPerRow Source layout — caller computes via bytesPerComponent * width
     * @param bytesPerImage Source layout — bytesPerRow * height for 2D, or per slice for 3D
     */
    void QueueBlit_Texture(Allocation alloc,
                           MTL::Texture* dstTexture, u32 mipLevel, u32 slice,
                           u32 originX, u32 originY, u32 originZ,
                           u32 width, u32 height, u32 depth,
                           u32 bytesPerRow, u32 bytesPerImage);

    /**
     * @brief Encode all pending blits into the given command buffer
     * @details Creates a single MTLBlitCommandEncoder on cmd, encodes all queued
     *          blits for the current frame, ends encoding, and clears the queue.
     *          Must be called BEFORE any user render/compute passes on cmd so
     *          that staging uploads are visible to subsequent passes.
     */
    [[nodiscard]] bool EncodePendingBlits(MTL::CommandBuffer* cmd, Batch& recording);
    void Cancel(Batch& recording);

    /**
     * @brief Blocking flush — used when no per-frame command buffer is available
     * @details Allocates staging, queues blit, creates a one-shot transfer cmdbuf,
     *          commits, and waits for completion. Preserves legacy asset-load
     *          semantics. Caller passes allocation/blit params via the same APIs
     *          (Allocate + QueueBlit_*) before calling this.
     */
    void FlushBlocking();

    /**
     * @brief Whether the allocator has been initialized
     */
    bool IsInitialized() const { return device_ != nullptr; }

private:
    struct PendingBlit {
        u64           sequence = 0;
        // Source
        Page          srcBuffer;
        u64           srcOffset  = 0;

        // Scene unload may release the RHI owner before the next encoder
        // consumes this upload. The command buffer retains it after encoding.
        NS::SharedPtr<MTL::Buffer>  dstBuffer;
        NS::SharedPtr<MTL::Texture> dstTexture;

        // Buffer blit params
        u64           dstBufferOffset = 0;

        // Texture blit params
        u32           mipLevel        = 0;
        u32           slice           = 0;
        u32           originX         = 0;
        u32           originY         = 0;
        u32           originZ         = 0;
        u32           width           = 0;
        u32           height          = 0;
        u32           depth           = 0;
        u32           bytesPerRow     = 0;
        u32           bytesPerImage   = 0;

        u64           size            = 0;  // For buffer blits
        bool          isTexture       = false;
    };

    struct FramePool {
        Page                      buffer;
        u64                       offset  = 0;        // Current bump offset
        u64                       capacity = 0;
    };

    MTL::Device*         device_           = nullptr;  // Retained
    MTL::CommandQueue*   transferQueue_    = nullptr;  // Not retained (caller owns)
    FramePool            pools_[FRAME_COUNT];
    Batch                pending_;
    u64                  nextSequence_ = 0;
    u32                  currentFrame_     = 0;
    bool                 initialized_      = false;
};

} // namespace prism::graphics::rhi

/**
 * @file MetalCommandBuffer.h
 * @brief Metal 命令缓冲区实现
 * @details 实现 Metal 平台的命令记录和提交
 * @author GameEngine VulkanCPP Team
 * @date 2026-01-07
 * @version 0.1.0
 */

#pragma once

#include "MetalCommon.h"
#include "MetalStagingAllocator.h"
#include "../../Core/RHICommand.h"
#include <Metal/Metal.hpp>

namespace prism::graphics::rhi {

class MetalDevice;
struct EncoderTimestamps;

/**
 * @brief Metal 命令缓冲区
 */
class MetalCommandBuffer : public RHICommandBuffer {
    friend class MetalDevice;
    template<typename T> friend class RHIAllocator;  // P4c-F7: allocator 就地构造 secondary
public:
    /**
     * @brief 构造函数
     * @param device 设备引用
     * @param type 命令队列类型
     */
    MetalCommandBuffer(MetalDevice& device, CommandQueueType type);
    
    /**
     * @brief 析构函数
     */
    ~MetalCommandBuffer() override;

    // === RHICommandBuffer 接口实现 ===
    
    bool Initialize() override;
    
protected:
    void destroyImpl() override;
    bool resetImpl() override;
    bool beginImpl() override;
    bool endImpl() override;
    bool submitImpl(u32 waitFlags) override;
    bool waitForCompletionImpl() override;

public:
    // === 渲染命令 ===
    void BeginRenderPass(const RenderPassDesc& desc) override;
    void BeginRenderPass(RenderPassHandle renderPass) override;
    
    /**
     * @brief 开始并行渲染通道
     * @details 使用 MTLParallelRenderCommandEncoder 并行记录渲染命令
     */
    void BeginParallelRenderPass(const RenderPassDesc& desc);
    void BeginParallelRenderPass(RenderPassHandle renderPass);

    /**
     * @brief 创建并行子命令缓冲区
     * @return 用于并行记录的子命令缓冲区
     */
    MetalCommandBuffer* CreateSecondaryCommandBuffer();

    // P4c-F7: Core 统一虚函数对接(parallel 子 encoder 路径)
    CommandBufferHandle BeginSecondaryCommandBuffer(const SecondaryCommandBufferDesc& desc) override;
    void ExecuteSecondaryCommandBuffers(u32 count, CommandBufferHandle* secondaries) override;

    void EndRenderPass() override;
    void SetViewport(const ViewportDesc& viewport) override;
    void ClearDepthAttachmentRect(u32 x, u32 y, u32 width, u32 height) override;
    void SetScissor(const Rect& scissor) override;
    void BindGraphicsPipeline(PipelineHandle pipeline) override;
    void BindVertexBuffers(u32 firstSlot, u32 slotCount, const ResourceHandle* buffers, const u64* offsets) override;
    void BindIndexBuffer(ResourceHandle buffer, DataFormat format, u64 offset) override;
    void BindDescriptorSets(PipelineBindPoint bindPoint,
                           PipelineLayoutHandle pipelineLayout,
                           u32 firstSet,
                           u32 setCount,
                           const DescriptorSetHandle* descriptorSets,
                           u32 dynamicOffsetCount,
                           const u32* dynamicOffsets) override;
    void PushConstants(PipelineLayoutHandle layout, ShaderStage stageFlags,
                      u32 offset, u32 size, const void* pValues) override;
    void SetComputeBytes(u32 index, const void* data, u32 size) override;
    void WriteTimestamp(QueryPoolHandle queryPool, u32 queryIndex) override;
    void Draw(u32 vertexCount, u32 startVertex, u32 instanceCount, u32 startInstance) override;
    void DrawIndexed(u32 indexCount, u32 startIndex, u32 baseVertex, u32 instanceCount, u32 startInstance) override;
    void DrawIndirect(ResourceHandle buffer, u64 offset, u32 drawCount) override;

    // === 计算命令 ===
    void BindComputePipeline(PipelineHandle pipeline) override;
    void Dispatch(u32 groupCountX, u32 groupCountY, u32 groupCountZ) override;
    void DispatchIndirect(ResourceHandle buffer, u64 offset) override;
    
    // Metal 特有扩展
    void BindComputeBuffers(u32 firstSlot, u32 slotCount, const ResourceHandle* buffers, const u64* offsets);
    void BeginComputePassWithTimestamps(QueryPoolHandle queryPool, u32 beginIndex, u32 endIndex);
    void BeginBlitPassWithTimestamps(QueryPoolHandle queryPool, u32 beginIndex, u32 endIndex);
    static void BindEncoderTimestamps(RHICommandBuffer* cmd, EncoderTimestamps* timing);
    double GetLastGpuDurationMs() const { return lastGpuDurationMs_; }

    MTL::RenderCommandEncoder* GetCurrentRenderEncoder() const { return (MTL::RenderCommandEncoder*)currentEncoder_; }

    MTL::CommandBuffer* GetNative() const { return mtlCommandBuffer_; }

    // === 资源命令 ===
    void CopyBuffer(ResourceHandle src, ResourceHandle dst, u64 srcOffset, u64 dstOffset, u64 size) override;
    void CopyBufferToTexture(ResourceHandle srcBuffer, ResourceHandle dstTexture, const BufferTextureCopyRegion* regions, u32 regionCount) override;
    void CopyTextureToBuffer(ResourceHandle srcTexture, ResourceHandle dstBuffer, const BufferTextureCopyRegion* regions, u32 regionCount) override;
    void BlitTexture(ResourceHandle src, ResourceHandle dst, const TextureBlitRegion* regions, u32 regionCount, FilterMode filter) override;
    void GenerateMipmaps(ResourceHandle texture) override;
    void InsertBarrier(const ResourceBarrier* barriers, u32 barrierCount) override;
    void MemoryBarrier(PipelineStage srcStageMask, PipelineStage dstStageMask, AccessFlag srcAccessMask, AccessFlag dstAccessMask) override;

private:
    SyncHandle signalFence_{handles::INVALID_SYNC};
    SyncHandle guardEventHandle_ = handles::INVALID_SYNC;
    u64 guardValue_ = 0;

    /**
     * @brief 结束当前编码器
     * @details 如果有活跃的编码器，结束它
     */
    void endCurrentEncoder();
    void failRenderPass(const char* reason);
    bool bindRenderEncoder(MTL::RenderCommandEncoder* encoder);

    /**
     * @brief 获取或创建Blit编码器
     */
    MTL::BlitCommandEncoder* getBlitEncoder();
    
    /**
     * @brief 获取或创建Compute编码器
     */
    MTL::ComputeCommandEncoder* getComputeEncoder();
    
    // 注意: RenderEncoder必须通过BeginRenderPass创建
    /**
     * @brief Secondary CommandBuffer 构造(包装 parallel 子 encoder)
     * @details P4c-F7 起 public:RHIAllocator 的内部容器(utl::vector/FreeList)
     *          placement-new 需要访问权(friend 不级联)。仅经
     *          BeginSecondaryCommandBuffer 使用,外部不要直接构造。
     */
public:
    MetalCommandBuffer(MetalDevice& device, CommandQueueType type, MTL::RenderCommandEncoder* encoder);

private:
    MTL::CommandBuffer* mtlCommandBuffer_{nullptr}; ///< Metal命令缓冲区
    MetalStagingAllocator::Batch uploads_;
    NS::AutoreleasePool* pool_{nullptr};            ///< 自动释放池
     // 并行渲染支持
    MTL::ParallelRenderCommandEncoder* parallelRenderEncoder_{nullptr};
    bool isSecondary_{false};
    bool renderPassFailed_{false};
    
    // 当前活动编码器状态
    enum class EncoderType { None, Render, Compute, Blit };
    struct PendingEncoderTimestamp {
        QueryPoolHandle pool = handles::INVALID_QUERY_POOL;
        u32 beginIndex = 0;
        u32 endIndex = 0;
        bool active = false;
    };
    PendingEncoderTimestamp pendingComputeTimestamp_{};
    PendingEncoderTimestamp pendingBlitTimestamp_{};
    EncoderTimestamps* encoderTimestamps_ = nullptr;
    void trackEncoder(PendingEncoderTimestamp& pending, const char* stage);
    void trackRenderEncoder(MTL::RenderPassDescriptor* passDesc, const RenderPassDesc& desc);
    double lastGpuDurationMs_ = 0.0;
    EncoderType currentEncoderType_{EncoderType::None};
    MTL::CommandEncoder* currentEncoder_{nullptr};
    
    // 渲染状态跟踪
    MTL::PrimitiveType currentPrimitiveType_{MTL::PrimitiveTypeTriangle};
    MTL::IndexType currentIndexType_{MTL::IndexTypeUInt32};
    MTL::Buffer* currentIndexBuffer_{nullptr};
    // 当前 render encoder 内是否成功绑定过 PSO（管线创建失败的模块发起的
    // Draw 会被跳过——否则 Metal 校验层断言 "renderPipelineState must be
    // set" 终止进程，2026-11-27 真机 GPU 捕获实测）。
    bool renderPSOBound_{false};
    PipelineHandle currentGraphicsPipeline_{handles::INVALID_PIPELINE};
    NS::UInteger currentIndexBufferOffset_{0};

    // TEMP DIAG (2026-11-27 shadow layer-④): last-bound vertex-slot-0 buffer —
    // the shadow VS reads its VP from [[buffer(0)]]. Draw-time log prints this
    // pointer + the first floats of its contents, proving which matrix the GPU
    // will actually consume for the shadow pass.
    const void* diagLastSlot0Native_{nullptr};
    u64 diagLastSlot0Offset_{0};
    u64 diagLastSlot0Length_{0};
    // TEMP DIAG: same tracking for vertex slot 3 (shadow VS instanceModels).
    const void* diagLastSlot3Native_{nullptr};
    u64 diagLastSlot3Offset_{0};
    u64 diagLastSlot3Length_{0};
    
    // 计算状态跟踪
    MTL::Size currentThreadGroupSize_{1, 1, 1};
    // 最后一次成功绑定的 compute pipeline state——新 compute encoder 创建时
    // 自动重绑（encoder-per-barrier 语义下，"bind→barrier→dispatch"的遗留
    // pass 模式才能跨 encoder 存活；否则 Dispatch 被守卫静默跳过）。
    MTL::ComputePipelineState* lastComputePipelineState_{nullptr};
    // 与 pipeline 同步缓存的 descriptor set——barrier 结束 encoder 会同时
    // 丢 pipeline 与 set 绑定，两者必须一起重放。
    DescriptorSetHandle lastComputeSetHandle_{rhi::handles::INVALID_DESCRIPTOR_SET};
    // The encoder instance BindComputePipeline last bound a pipeline on.
    // Dispatch refuses to encode unless this STILL equals the current encoder:
    // a plain bool leaked stale "bound" state across encoder/buffer transitions
    // and let unguarded dispatches fault the GPU ("洋红" device hangs that
    // starved WindowServer into a kernel panic).
    MTL::ComputeCommandEncoder* computePipelineBoundEncoder_{nullptr};

    // 线程调试
    std::thread::id recordingThreadId_;
};

} // namespace prism::graphics::rhi

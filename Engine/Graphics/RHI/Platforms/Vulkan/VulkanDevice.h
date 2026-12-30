/**
 * @file VulkanDevice.h
 * @brief Vulkan 设备实现（CRTP）
 * @details Phase 1: 仅 VkInstance + VkPhysicalDevice + VkDevice + 三 queue + debug messenger。
 *          Phase 2 起加入 VMA allocator 和资源 allocators。
 * @author GameEngine VulkanCPP Team
 * @date 2026-07-26
 * @version 0.1.0
 */

#pragma once

#include "VulkanCommon.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

#include <memory>
#include <atomic>
#include <mutex>
#include <unordered_map>

#include "../../Core/RHIDevice.h"
#include "../../Core/RHIAllocator.h"
#include "../../Core/FrameSlotCompletion.h"
#include "VulkanBuffer.h"
#include "VulkanSync.h"
#include "VulkanQuery.h"
#include "VulkanStagingAllocator.h"
#include "VulkanTexture.h"

namespace prism::graphics::rhi {

// Phase 3 前向声明(定义在各自 .h,include 在 .cpp 内避免循环)
class VulkanCommandBuffer;
// Phase 4 前向声明
class VulkanShader;
class VulkanSampler;
class VulkanDescriptorSetLayout;
class VulkanPipelineLayout;
class VulkanDescriptorSet;
class VulkanPipeline;
class VulkanRenderPass;

/**
 * @brief Vulkan 设备实现类
 * @details 继承 RHIDevice<VulkanDevice>，CRTP 静态分发。
 *          Phase 1: instance / physical / logical device / queues / debug messenger。
 *          Phase 2: VMA allocator + VulkanBuffer + VulkanSync + VulkanQuery + Staging。
 *          Phase 3: VulkanTexture + VulkanCommandBuffer(Copy/Blit/Barrier/Mipmap)。
 *          Phase 4+: shader、pipeline、swapchain 等逐步填充。
 */
class VulkanDevice : public RHIDevice<VulkanDevice> {
    friend class RHIDevice<VulkanDevice>;
    friend class VulkanBuffer;
    friend class VulkanTexture;
    friend class VulkanCommandBuffer;
    friend class VulkanShader;
    friend class VulkanSampler;
    friend class VulkanDescriptorSetLayout;
    friend class VulkanPipelineLayout;
    friend class VulkanDescriptorSet;
    friend class VulkanPipeline;
    friend class VulkanRenderPass;
    friend class VulkanSwapChain;

public:
    explicit VulkanDevice(const DeviceDesc& desc);
    ~VulkanDevice() override;

    // P0-B: 首帧 priming——创建后立即把纹理转到一个明确定义的初始 layout
    // （一次性提交）。用途：模块三缓冲纹理在被 RG 声明/手工 barrier 触达前
    // 就被 raw descriptor 绑成 SampledImage（承诺 SHADER_READ_ONLY），
    // 首帧 submit 会报"expects SRO, actual UNDEFINED"。
    void PrimeTextureLayout(rhi::ResourceHandle texture);

    // R12-3.4: 代际保护的延迟纹理释放（见 RHIDeviceBase::RetireTexture 与
    // RHIAllocator 的 retire 队列注释）。Vulkan 实现：双释放护栏 + 槽位入队；
    // 帧时钟由 beginFrameImpl 的 TickRetires 驱动。
    void RetireTexture(rhi::ResourceHandle texture) override;
    bool DestroyTextureAfterCompletion(rhi::ResourceHandle texture, u64 lastUseTicket,
                                       u64 completedTicket) override;
    bool DestroyBufferAfterCompletion(rhi::ResourceHandle buffer, u64 lastUseTicket,
                                      u64 completedTicket);

    VkInstance GetNativeInstance() const { return instance_; }
    VkPhysicalDevice GetNativePhysicalDevice() const { return physicalDevice_; }
    VkDevice GetNativeDevice() const { return device_; }
    void SetDisplayAuditFrame(u32 frame) { audit_present_id_ = display_timing_enabled_ ? frame+1u : 0u; }
    u32 ConsumeDisplayAuditId() { const u32 id=audit_present_id_; audit_present_id_=0; return id; }
    VkResult GetLastWaitIdleResult() const { return lastWaitIdleResult_.load(std::memory_order_acquire); }
    u64 GetLifecycleGeneration() const { return lifecycleGeneration_; }
    bool MemoryBudgetEnabled() const { return memoryBudgetEnabled_; }
    VkQueue GetGraphicsQueue() const { return graphicsQueue_; }
    VkQueue GetComputeQueue() const { return computeQueue_; }
    VkQueue GetTransferQueue() const { return transferQueue_; }
    u32 GetGraphicsQueueFamily() const { return graphicsQueueFamily_; }

    /// VMA 实例(给 VulkanBuffer/VulkanStagingAllocator 等用)
    VmaAllocator GetVmaAllocator() const { return vmaAllocator_; }
    VulkanStagingAllocator& GetStagingAllocator() { return stagingAllocator_; }
    u64 GetDeviceLocalHeapBytes() const { return deviceLocalHeapBytes_; }
    bool IsDiscreteGpu() const { return isDiscreteGpu_; }
    u32 GetNonCoherentAtomSize() const { return nonCoherentAtomSize_; }

    /// P2.1:  graphics queue 提交串行化 + 提交序票务（与 P2GeometryPagePool 同款语义）。
    bool SubmitOnGraphicsQueue(const VkSubmitInfo& info, VkFence fence = VK_NULL_HANDLE,
                               u64* outTicket = nullptr);

    /// P2.2: one graphics submit, many buffer copies, one fence wait.
    /// Does not call vkQueueWaitIdle. The fence wait happens after the queue mutex is released.
    struct P2GeometryCopyDesc {
        ResourceHandle buffer{};
        u64 dstOffset = 0;
        u64 size = 0;
        const void* src = nullptr;
    };
    bool SubmitGeometryCopyBatch(const P2GeometryCopyDesc* copies, u32 count, u64& outTicket);
    GraphicsSubmissionTimeline& GraphicsTimeline() { return graphicsTimeline_; }
    const GraphicsSubmissionTimeline& GraphicsTimeline() const { return graphicsTimeline_; }

    /// Phase 4b: SwapChain 需要把 wrap 模式的 backbuffer 注册到 allocator,
    /// 这样 InsertBarrier(via GetTexture(handle)) 才能找到。
    RHIAllocator<VulkanTexture>& GetTextureAllocator() { return *textureAllocator_; }

    /// P4c-F4: 当前是否有 VulkanCommandBuffer 处于 recording 状态
    /// (beginImpl ++, endImpl/resetImpl --)。纹理 updateData 等上传路径据此
    /// 分流:帧内走 staging 队列(primary 在 Begin 和 End 编码，零逐次等待),
    /// 无帧上下文走同步 one-shot(资产加载期语义)。
    bool IsFrameRecording() const { return recordingCount_.load() > 0; }
    void IncrementRecording() { recordingCount_.fetch_add(1); }
    void DecrementRecording() {
        u32 v = recordingCount_.load();
        recordingCount_.store(v > 0 ? v - 1 : 0);
    }

    // ========================================================================
    // P4c-F6: SetComputeBytes >128B 隐式 UBO 回退
    // ========================================================================
    /// 隐式 UBO 绑定的保留 set 索引(shader 布局约定见 RHIShaderCommon.glsl)
    static constexpr u32 kImplicitComputeSetIndex = 3;

    u32 GetMaxPushConstantsSize() const { return maxPushConstantsSize_; }

    struct ImplicitUBOAlloc {
        void* dst      = nullptr;  // CPU 写入目标(持久映射)
        u64  offset    = 0;        // buffer 内偏移(descriptor 动态偏移用)
        bool valid     = false;
    };
    /// 分配隐式 compute UBO 区段(256B 对齐)。per-frame region ring:
    /// region 随 currentFrameIndex_ 切换并归零 bump(帧 N-3 fence 已等过,
    /// 复用安全 — 与 staging pool 同款论证)。容量耗尽返回 invalid。
    ImplicitUBOAlloc AllocImplicitComputeUBO(u32 size);
    VkDescriptorSet GetImplicitComputeDescSet() const { return implicitComputeDescSet_; }
    VkDescriptorSetLayout GetImplicitComputeSetLayout() const { return implicitComputeSetLayout_; }
    VkDescriptorSetLayout GetEmptyPaddingSetLayout() const { return emptyPaddingSetLayout_; }

    // The request flag alone cannot certify that errors reach the host.
    bool HasActiveValidation() const {
        return validationEnabled_ && debugMessenger_ != VK_NULL_HANDLE;
    }
    // True when PRIMAL_VULKAN_SYNC_VALIDATION requested synchronization validation
    // and the validation layer was actually enabled for this instance.
    bool SyncValidationEnabled() const { return syncValidationEnabled_; }

    /// Debug utils 设对象名函数(给资源挂 label)
    PFN_vkSetDebugUtilsObjectNameEXT GetDebugUtilsSetObjectName() const {
        return vkSetDebugUtilsObjectName_;
    }

    /// T6.3 sub-B: descriptor indexing 能力（见 RHIDeviceBase::SupportsDescriptorIndexing）。
    /// createLogicalDevice 时查询 + 启用（Vulkan 1.2 core 或 VK_EXT_descriptor_indexing），
    /// 需 descriptorBindingPartiallyBound + shaderStorageBufferArrayNonUniformIndexing 同时支持。
    bool SupportsDescriptorIndexing() const override { return descriptorIndexingSupported_; }
    bool SupportsDepthAttachmentRectClear() const override { return true; }
    bool SupportsFragmentStorageWrites() const override { return fragmentStorageWrites_; }
    /// Phase 3: Per-type lookup(tests + 外部 caller 用)
    // Test-host diagnostics use the existing allocation to inspect VMA metadata.
    // Returning the allocation avoids exposing protected buffer operations.
    VmaAllocation GetBufferAllocation(ResourceHandle handle) {
        const auto* buffer = GetBuffer(handle);
        return buffer ? buffer->GetAllocation() : nullptr;
    }
    VulkanTexture* GetTexture(ResourceHandle handle);
    bool GetTextureSize(ResourceHandle texture, u32& width, u32& height) override;
    DataFormat GetTextureFormat(ResourceHandle texture) override;
    /// Vulkan-only read-only diagnostic metadata; does not expose/map storage.
    /// F0-11: 提升为 RHIDeviceBase 虚接口 override（签名不变，调用方零改动）。
    bool GetBufferByteSize(ResourceHandle buffer, u64& bytes) override;
    VulkanCommandBuffer* GetCommandBuffer(CommandBufferHandle handle);

    /// Phase 4: Per-type lookup
    VulkanShader*              GetShader(ShaderHandle handle);
    VulkanSampler*             GetSampler(SamplerHandle handle);
    VulkanDescriptorSetLayout* GetDescriptorSetLayout(DescriptorSetLayoutHandle handle);
    VulkanPipelineLayout*      GetPipelineLayout(PipelineLayoutHandle handle);
    VulkanDescriptorSet*       GetDescriptorSet(DescriptorSetHandle handle);
    VulkanPipeline*            GetPipeline(PipelineHandle handle);
    VulkanRenderPass*          GetRenderPass(RenderPassHandle handle);

    // T4.6.5 part 32: GetSync hoisted to public so tests can call ResetFence()
    // on a freshly-created fence to validate timeout behavior. Previously
    // protected with comment "future 可能 hoist 出来" — that future is now.
    VulkanSync* GetSync(SyncHandle handle) {
        if (handle == handles::INVALID_SYNC) return nullptr;
        return syncAllocator_.Get(static_cast<u32>(handle));
    }

    // P2.3 tests check that a dynamic UBO slice carries UNIFORM usage.
    VulkanBuffer* GetBuffer(ResourceHandle handle) {
        if (handle == handles::INVALID_RESOURCE) return nullptr;
        return bufferAllocator_.GetChecked(static_cast<u64>(handle));
    }

protected:
    // === CRTP 实现接口 ===
    bool initializeImpl();
    void shutdownImpl();
    void waitIdleImpl() const;
    bool WaitIdleConfirmed() const override;
    void beginFrameImpl();
    void endFrameImpl();
    void presentImpl();
    void queryDeviceInfo(DeviceInfo& info);
    u32 getCurrentFrameIndexImpl() const;
    double getTimestampPeriodImpl() const { return timestampPeriodNs_; }

    // === Per-type lookup(friend 子类用) ===
    VulkanQueryPool* GetQueryPool(QueryPoolHandle handle) {
        if (handle == handles::INVALID_QUERY_POOL) return nullptr;
        return queryPoolAllocator_.Get(static_cast<u32>(handle));
    }

    // === Phase 2 资源创建 ===
    SyncHandle createSyncImpl();
    bool waitForSyncImpl(SyncHandle handle, u32 timeoutMs);
    void destroySyncImpl(SyncHandle handle);

    QueryPoolHandle createQueryPoolImpl(const QueryPoolDesc& desc);
    QueryPoolHandle TakeUploadQueries() override {
        return idle_upload_queries_.exchange(handles::INVALID_QUERY_POOL);
    }
    void ReturnUploadQueries(QueryPoolHandle pool) override {
        auto empty = handles::INVALID_QUERY_POOL;
        if (!idle_upload_queries_.compare_exchange_strong(empty, pool)) DestroyQueryPool(pool);
    }
    void destroyQueryPoolImpl(QueryPoolHandle handle);
    bool getQueryPoolResultsImpl(QueryPoolHandle handle, u32 firstQuery, u32 queryCount, void* data, size_t stride);

    ResourceHandle createBufferImpl(const BufferDesc& desc);
    void destroyBufferImpl(ResourceHandle handle);
    void* mapBufferImpl(ResourceHandle handle, u64 offset, u64 size);
    void unmapBufferImpl(ResourceHandle handle);
    void setBufferDirtySizeImpl(ResourceHandle handle, u64 size);

    // ODR-bypass:跨 dylib 边界时,RHIResource singleton 分裂,必须经设备本地查表
    bool UpdateBufferData(ResourceHandle handle, const void* data, u64 size, u64 offset = 0) override;

    // VT M0.7: 纹理子区域上传(页表/tile 更新),dispatch 到 VulkanTexture::updateRegion
    bool UpdateTextureRegion(ResourceHandle handle, const void* data, u64 size,
                             const TextureRegionUpdate& region) override;

    // T4.6.5 part 24.2 (B6 fix): Vulkan-spec query pool reset. Override base
    // virtual directly (no CRTP shim) — Metal/Dawn inherit empty default.
    void ResetQueryPool(QueryPoolHandle handle, u32 firstQuery, u32 queryCount) override;

    // === Phase 5: Shader 热重载 ===
    bool ReloadShader(ShaderHandle shader, const void* data, size_t size) override;
    void RegisterPipelineDependency(PipelineHandle pipeline, ShaderHandle shader);
    void UnregisterPipelineDependency(PipelineHandle pipeline);

    // === Phase 3+ 占位实现（仍返回 INVALID / no-op）===
    bool submitImpl(const QueueSubmitInfo& info);
    RHISwapChain* createSwapChainImpl(const SwapChainDesc& desc);
    void destroySwapChainImpl(RHISwapChain* swapChain);

    ResourceHandle createTextureImpl(const TextureDesc& desc);
    ResourceHandle createTextureViewImpl(const TextureViewDesc& desc);
    ShaderHandle createShaderImpl(const void* data, size_t size, ShaderStage stage, const char* entryPoint);

    PipelineHandle createGraphicsPipelineImpl(const GraphicsPipelineDesc& desc);
    PipelineHandle createComputePipelineImpl(const ComputePipelineDesc& desc);
    CommandBufferHandle createCommandBufferImpl(CommandQueueType type);
    SamplerHandle createSamplerImpl(const SamplerDesc& desc);
    DescriptorSetLayoutHandle createDescriptorSetLayoutImpl(const DescriptorSetLayoutDesc& desc);
    PipelineLayoutHandle createPipelineLayoutImpl(const PipelineLayoutDesc& desc);
    DescriptorSetHandle createDescriptorSetImpl(const DescriptorSetDesc& desc);
    void updateDescriptorSetsImpl(u32 writeCount, const WriteDescriptorSet* writes);

    RenderPassHandle createRenderPassImpl(const RenderPassDesc& desc);

    void destroyTextureImpl(ResourceHandle handle);
    void destroyShaderImpl(ShaderHandle handle);
    void destroyPipelineImpl(PipelineHandle handle);
    void destroyCommandBufferImpl(CommandBufferHandle handle);
    void destroySamplerImpl(SamplerHandle handle);
    void destroyDescriptorSetLayoutImpl(DescriptorSetLayoutHandle handle);
    void destroyPipelineLayoutImpl(PipelineLayoutHandle handle);
    void destroyDescriptorSetImpl(DescriptorSetHandle handle);
    void destroyRenderPassImpl(RenderPassHandle handle);

private:
    bool display_timing_enabled_{};
    u32 audit_present_id_{};
    bool createInstance();
    void destroyInstance();
    bool pickPhysicalDevice();
    bool createLogicalDevice();
    void destroyLogicalDevice();
    bool setupDebugMessenger();
    void teardownDebugMessenger();

    /// Find a queue family that supports `flags`. Returns UINT32_MAX on failure.
    u32 findQueueFamily(VkQueueFlags flags) const;

    /// VMA 实例创建 / 销毁
    bool createVmaAllocator();
    void destroyVmaAllocator();

    // === Native handles ===
    VkInstance instance_{VK_NULL_HANDLE};
    VkPhysicalDevice physicalDevice_{VK_NULL_HANDLE};
    VkDevice device_{VK_NULL_HANDLE};
    mutable std::atomic<VkResult> lastWaitIdleResult_{VK_NOT_READY};
    u64 lifecycleGeneration_=0;

    mutable std::mutex graphicsQueueMutex_;
    GraphicsSubmissionTimeline graphicsTimeline_{};

    VkQueue graphicsQueue_{VK_NULL_HANDLE};
    VkQueue computeQueue_{VK_NULL_HANDLE};
    VkQueue transferQueue_{VK_NULL_HANDLE};
    u32 graphicsQueueFamily_{UINT32_MAX};
    u32 computeQueueFamily_{UINT32_MAX};
    u32 transferQueueFamily_{UINT32_MAX};
    u32 nonCoherentAtomSize_{256};
    u64 deviceLocalHeapBytes_{0};
    bool isDiscreteGpu_{false};

    VkDebugUtilsMessengerEXT debugMessenger_{VK_NULL_HANDLE};
    PFN_vkDestroyDebugUtilsMessengerEXT destroyDebugMessenger_{nullptr};
    PFN_vkSetDebugUtilsObjectNameEXT vkSetDebugUtilsObjectName_{nullptr};

    // === Memory subsystem ===
    VmaAllocator vmaAllocator_{nullptr};
    VulkanStagingAllocator stagingAllocator_;

    // === Per-type free_list allocators ===
    u64 deferred_frame_counter_{0};   ///< R1/T0.13 deferred-release clock
    u64 textureRetireFrame_{0};       ///< R12-3.4 retire-queue clock (always ticking)
    RHIAllocator<VulkanBuffer>   bufferAllocator_;
    RHIAllocator<VulkanSync>     syncAllocator_;
    RHIAllocator<VulkanQueryPool> queryPoolAllocator_;
    // Per-mesh deferred destruction can exhaust MoltenVK counters before
    // the first frame drains the queue. Reuse one idle pair per device.
    std::atomic<QueryPoolHandle> idle_upload_queries_{handles::INVALID_QUERY_POOL};
    // Phase 3: Texture / CommandBuffer allocators — 不完整类型,用 unique_ptr 持有
    // (简化:直接用完整类型,因为 .h 已 include VulkanBuffer.h 模式;Phase 3 改成 ptr 或 fwd declare)
    // 用 forward declare + std::unique_ptr 简化头依赖
    std::unique_ptr<RHIAllocator<VulkanTexture>>    textureAllocator_;
    std::unique_ptr<RHIAllocator<VulkanCommandBuffer>> commandBufferAllocator_;
    // Phase 4 allocators(同样用 unique_ptr 因不完整类型)
    std::unique_ptr<RHIAllocator<VulkanShader>>              shaderAllocator_;
    std::unique_ptr<RHIAllocator<VulkanSampler>>             samplerAllocator_;
    std::unique_ptr<RHIAllocator<VulkanDescriptorSetLayout>> descriptorSetLayoutAllocator_;
    std::unique_ptr<RHIAllocator<VulkanPipelineLayout>>      pipelineLayoutAllocator_;
    std::unique_ptr<RHIAllocator<VulkanDescriptorSet>>       descriptorSetAllocator_;
    std::unique_ptr<RHIAllocator<VulkanPipeline>>            pipelineAllocator_;
    std::unique_ptr<RHIAllocator<VulkanRenderPass>>          renderPassAllocator_;

    float timestampPeriodNs_{1.0f};
    std::atomic<u32> currentFrameIndex_{0};

    // P4c-F4: recording 状态的 VulkanCommandBuffer 计数(见 IsFrameRecording)
    std::atomic<u32> recordingCount_{0};

    // === P4c-F6: SetComputeBytes >128B 隐式 UBO ===
    u32 maxPushConstantsSize_{128};
    VkBuffer              implicitComputeUBO_{VK_NULL_HANDLE};
    VmaAllocation         implicitComputeUBOAlloc_{nullptr};
    void*                 implicitComputeUBOMapped_{nullptr};
    u64                   implicitComputeUBOCapacity_{0};
    // descriptor range 实际写入值 = min(region 容量, maxUniformBufferRange)
    // （VUID-VkWriteDescriptorSet-descriptorType-00332；R9 收缩， AllocImplicit
    // ComputeUBO 以此为单次 payload 上限拒绝超限请求）
    u64                   implicitComputeUBORange_{0};
    u64                   implicitUBOOffset_[4] = {0, 0, 0, 0};  // per-frame-region bump
    u32                   implicitUBOLastRegion_{UINT32_MAX};
    VkDescriptorSetLayout implicitComputeSetLayout_{VK_NULL_HANDLE};
    VkDescriptorPool      implicitComputePool_{VK_NULL_HANDLE};
    VkDescriptorSet       implicitComputeDescSet_{VK_NULL_HANDLE};
    /// set 空档填充用(0 binding 的合法 DSL — NULL set layout 需
    /// graphicsPipelineLibrary feature,不可用)
    VkDescriptorSetLayout emptyPaddingSetLayout_{VK_NULL_HANDLE};

    // Tracked for shutdown ordering / diagnostics.
    bool validationEnabled_{false};
    bool syncValidationEnabled_{false};
    bool portabilitySubsetEnabled_{false};

    // T6.3 sub-B: descriptor indexing feature trio enabled at device creation.
    bool descriptorIndexingSupported_{false};
    bool fragmentStorageWrites_{false};
    bool memoryBudgetEnabled_{false};
    bool shaderSignedZeroInfNanPreserveFloat32_{false};

    // === Phase 5: Shader → Pipelines 依赖图(热重载用)===
    std::mutex pipelineDependencyMutex_;
    std::unordered_map<ShaderHandle, std::vector<PipelineHandle>> shaderToPipelines_;
};

u32 VulkanValidationErrorCount();
u32 VulkanSyncHazardCount();
void ResetVulkanValidationCounts();

} // namespace prism::graphics::rhi

#endif // ENABLE_VULKAN

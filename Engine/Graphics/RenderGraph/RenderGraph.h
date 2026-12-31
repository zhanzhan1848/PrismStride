#pragma once

#include "RenderGraphDefinitions.h"
#include "RenderGraphResource.h"
#include "RenderGraphPass.h"
#include "RenderGraphBuilder.h"
#include "Graphics/RHI/Core/FrameSlotCompletion.h"
#include "Graphics/RHI/Core/EncoderTimestamps.h"
#include <array>
#include <functional>
#include <memory>
#include <unordered_map>

namespace prism::graphics::rendergraph {

/**
 * @brief 渲染图管理器
 * @details 负责管理 Pass、资源以及图的编译和执行
 */
class RenderGraph {
    friend class RenderGraphBuilder;
public:
    RenderGraph(rhi::RHIDeviceBase& device);
    ~RenderGraph();

    // 清空图 (每帧调用)
    // Windowed hosts pass the physical slot acquired after their frame fence.
    void Clear(u32 acquiredSlot = UINT32_MAX);

    /**
     * @brief 添加一个 Pass
     */
    template<typename Data, typename SetupFn, typename ExecuteFn>
    const Data& AddPass(const std::string& name, RGPassType type, RGPassCategory category, SetupFn setup, ExecuteFn execute) {
        auto pass = std::make_unique<RenderGraphPassImpl<Data>>(name, type, category, setup, execute);
        auto* passPtr = pass.get();
        passes_.push_back(std::move(pass));

        RenderGraphBuilder builder(*this, passPtr);
        passPtr->Setup(builder);

        return passPtr->GetData();
    }

    /**
     * @brief 添加一个 Pass (Legacy)
     */
    template<typename Data, typename SetupFn, typename ExecuteFn>
    const Data& AddPass(const std::string& name, RGPassType type, SetupFn setup, ExecuteFn execute) {
        return AddPass<Data>(name, type, RGPassCategory::None, setup, execute);
    }

    /**
     * @brief 导入无描述符的外部纹理。缓冲区必须使用 ImportBuffer。
     * @param initialState 资源在导入时的真实 GPU 状态。Unknown 表示调用方未声明,
     *                     RG 无法生成正确的 from-initial-state barrier。
     *                     对于已知状态(如刚被作为 RenderTarget 写入)的导入资源,
     *                     应显式传入以保障跨 encoder 同步。
     */
    RGResourceHandle ImportResource(const std::string& name, rhi::ResourceHandle resource,
                                    rhi::ResourceState initialState = rhi::ResourceState::Unknown);

    /**
     * @brief 导入外部纹理
     * @param initialState 纹理在导入时的真实 GPU 状态(如 RenderTarget / UnorderedAccess / ShaderResource)
     */
    RGResourceHandle ImportTexture(const std::string& name, rhi::ResourceHandle resource,
                                    const rhi::TextureDesc& desc,
                                    rhi::ResourceState initialState = rhi::ResourceState::Unknown);

    /**
     * @brief 导入外部缓冲区
     * @param initialState 缓冲区在导入时的真实 GPU 状态
     */
    RGResourceHandle ImportBuffer(const std::string& name, rhi::ResourceHandle resource,
                                   const rhi::BufferDesc& desc = {},
                                   rhi::ResourceState initialState = rhi::ResourceState::Unknown);

    /**
     * @brief 获取输出资源 (标记为 Output，防止被剔除)
     */
    void MarkAsOutput(RGResourceHandle handle);

    /**
     * @brief 编译图
     * @details 执行剔除、依赖分析、资源分配等
     */
    void Compile();

    /**
     * @brief 执行图
     */
    void Execute(rhi::RHICommandBuffer* cmdBuffer);

    // Execute and report whether every active pass produced valid outputs.
    // Existing callers retain the legacy void entry point above.
    bool ExecuteChecked(rhi::RHICommandBuffer* cmdBuffer);
    // Optional boundary between completed passes on the same graphics queue.
    // The caller owns both commands. A null continuation aborts the recording.
    // The graph keeps one logical resource lifetime and timestamp sequence.
    using ContinueRecording = std::function<rhi::RHICommandBuffer*()>;
    bool ExecuteChecked(rhi::RHICommandBuffer* cmdBuffer, size_t prefixPasses,
                        const ContinueRecording& resume);

    // The host resolves tracked graph recordings through its real submission path.
    void SetTrackedRecordingSlot(u32 slot) { trackedRecordingSlot_ = slot; }
    bool SubmitTrackedResources(u32 slot);
    void PollTrackedResources(u32 slot);
    void CancelTrackedResources();
    void CompleteTrackedResourcesAfterWait(bool recordingExecuted);
    void QuarantineTrackedResources();
    bool HasTrackedResourcesInRecording() const { return hasTrackedRecording_; }
    bool CanRetireTrackedTexture() const { return !hasTrackedRecording_ && !trackedCompletionUncertain_; }
    void RetireTrackedTexture(rhi::ResourceHandle texture);
    u64 GetTrackedPendingSubmissions() const {
        return trackedSubmissions_.Submitted() - trackedSubmissions_.Completed();
    }

    // 内部接口供 Builder 使用
    rhi::RHIDeviceBase& GetDevice() { return device_; }
    RGResourceHandle CreateTexture(const std::string& name, const rhi::TextureDesc& desc);
    RGResourceHandle CreateBuffer(const std::string& name, const rhi::BufferDesc& desc);

    // Debug 接口
    const utl::vector<RenderGraphPass*>& GetPasses() const { return activePasses_; }
    const utl::vector<std::unique_ptr<RenderGraphResource>>& GetResources() const { return resources_; }
    std::string DumpGraphViz() const;

    RenderGraphResource* GetResource(RGResourceHandle handle);

    // 最近一次完整有效读回的各 Pass GPU 耗时 (ms)。同名 Pass 的耗时相加。
    // 仅 HasFreshTimestampResults() 为 true 时代表本次新读回。
    const std::unordered_map<std::string, double>& GetPassExecutionTimes() const { return passExecutionTimes_; }
    const auto& GetPassesWithoutDispatch() const { return noDispatchPasses_; }
    bool AreTimestampsEnabled() const { return timestampsEnabled_; }
    u64 GetTimestampRecordingSequence() const { return timestampRecordingSequence_; }
    u64 GetTimestampResolvedSequence() const { return timestampResolvedSequence_; }
    bool HasFreshTimestampResults() const { return timestampResultsFresh_; }
    bool WasTimestampQueryReadSuccessful() const { return timestampQueryReadOk_; }
    double GetTimestampQueryReadCpuMs() const { return timestampQueryReadCpuMs_; }
    u64 GetTimestampReadMin() const { return timestampReadMin_; }
    u64 GetTimestampReadMax() const { return timestampReadMax_; }
    u64 GetTimestampPreviousBound() const { return timestampPreviousBound_; }
    size_t GetPoolSize() const { return resourcePool_.size(); }

private:
    void CleanupPool();
    void RegisterResourceRead(RenderGraphPass* pass, RGResourceHandle handle, rhi::ResourceState state);
    void RegisterResourceWrite(RenderGraphPass* pass, RGResourceHandle handle, rhi::ResourceState state);

private:
    struct PooledResource {
        rhi::ResourceHandle handle;
        rhi::TextureDesc texDesc;
        rhi::BufferDesc bufDesc;
        u64 lastUsedFrame = 0;
        bool isTexture = false;
        bool submissionTracked = false;
        bool recorded = false;
        bool quarantined = false;
        bool discarded = false;
        u64 lastSubmission = 0;
    };

    // 编译阶段子步骤
    void CullPasses();
    void CalculateResourceLifetimes();
    void AllocateResources();
    void InsertBarriers();

    rhi::RHIDeviceBase& device_;
    utl::vector<std::unique_ptr<RenderGraphPass>> passes_;
    utl::vector<std::unique_ptr<RenderGraphResource>> resources_;
    
    // 资源查找表 (Name -> Handle) - 仅用于调试或查找
    std::unordered_map<std::string, RGResourceHandle> resourceMap_;
    // An allocator slot is unique within its resource class only. Legacy
    // texture imports must still alias explicitly described textures.
    using ImportMap = std::unordered_map<rhi::ResourceHandle, RGResourceHandle>;
    ImportMap importedTextures_, importedBuffers_;
    RGResourceHandle ResolveImportIdentity(const ImportMap& imports, const std::string& name,
                                           rhi::ResourceHandle resource);

    // 执行顺序 (经过拓扑排序和剔除后)
    utl::vector<RenderGraphPass*> activePasses_;

    // 资源池
    utl::vector<PooledResource> resourcePool_;
    u64 currentFrame_ = 0;
    rhi::GraphicsSubmissionTimeline trackedSubmissions_;
    std::array<u64, 3> trackedSlotTickets_{};
    struct RetiredTexture { rhi::ResourceHandle handle; u64 ticket; };
    utl::vector<RetiredTexture> retiredTextures_;
    u32 trackedRecordingSlot_ = UINT32_MAX;
    u64 trackedRecordingSerial_ = 0;
    bool hasTrackedRecording_ = false;
    bool trackedCompletionUncertain_ = false;
    bool auditTrackedResources_ = false;

    // Immutable for this graph's lifetime. Exact PRIMAL_RG_TIMESTAMPS=0 only
    // disables diagnostics, independently of all production synchronization.
    bool timestampsEnabled_=true;
    // GPU时间戳查询
    struct FrameQueryData {
        rhi::QueryPoolHandle queryPool = rhi::handles::INVALID_QUERY_POOL;
        u32 capacity = 0;
        struct Pass { std::string name; bool noDispatch = false; };
        utl::vector<Pass> passes; // Index i corresponds to queries 2*i and 2*i+1
        rhi::EncoderTimestamps encoders;
        u64 recordingSequence = 0;
        u64 slotSerial = 0;
        u64 lastSampleEnd = 0;
        bool ready = false;
        bool submitted = false;
    };
    // Synchronous graph users have no frame-slot publisher. Keep their
    // diagnostic ring separate from all three in-flight window submissions.
    static constexpr u32 standaloneQueryCount = 2;
    std::array<FrameQueryData, standaloneQueryCount + 3> queryFrames_{};
    u32 currentQueryFrameIndex_ = 0;
    u32 standaloneQueryIndex_ = 0;
    bool querySlotAvailable_ = true;
    
    std::unordered_map<std::string, double> passExecutionTimes_;
    utl::vector<std::string> noDispatchPasses_;
    u64 timestampRecordingSequence_ = 0;
    u64 timestampResolvedSequence_ = 0;
    bool timestampResultsFresh_ = false;
    bool timestampQueryReadOk_ = false;
    double timestampQueryReadCpuMs_ = -1.0;
    u64 timestampLastStart_ = 0, timestampLastTickBound_ = 0, timestampReadMin_ = 0, timestampReadMax_ = 0, timestampPreviousBound_ = 0;

    void ConfirmTimestampSubmission(u32 slot);
    void ResolveTimestamps();
    void ReportEncoderTimestamps(FrameQueryData& frame, const u64* markers);
};

} // namespace prism::graphics::rendergraph

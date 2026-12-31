#include "RenderGraph.h"
#include "RenderGraphCpuTiming.h"
#include "P0GraphAudit.h"
#include "Graphics/Utilities/CPUStallAudit.h"
// F0-11 (D3D12 M0): pass timestamp 审计经平台中立入口分派（Vulkan 特化在
// Platforms/Vulkan/VulkanPassTimestampEntry.cpp 静态注册；未注册后端 no-op，
// 与旧 ENABLE_VULKAN 平台门行为一致）。共享代码不再 include 后端头。
#include "Graphics/RHI/Core/RHIPassTimestampAudit.h"
#include "LumenCompareCapture.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stack>
#include <unordered_set>
#include "Engine/Common/CoreLogStream.h"
#include "P0GraphAudit.inl"

namespace prism::graphics::rendergraph {

RenderGraph::RenderGraph(rhi::RHIDeviceBase& device) : device_(device) {
    const char* audit = std::getenv("PRIMAL_P3_RG_AUDIT");
    auditTrackedResources_ = audit && std::strcmp(audit, "1") == 0;
    const char* timestamps=std::getenv("PRIMAL_RG_TIMESTAMPS");
    timestampsEnabled_=!(timestamps && std::strcmp(timestamps,"0")==0);
    // Log each actual policy once per process, not once per rebuilt graph.
    static std::atomic<bool> logged[2]{};
    if(!logged[timestampsEnabled_?1:0].exchange(true,std::memory_order_relaxed)) {
        PRIMAL_LOG_STREAM(Info,"Render")<<"[RG_TIMESTAMPS] enabled="<<timestampsEnabled_
            <<" policy=construction-time diagnostic_only=1"<<std::endl;
    }
}

RenderGraph::~RenderGraph() {
    Clear();
    
    // Destroy all pooled resources
    for (const auto& res : resourcePool_) {
        if (res.isTexture) {
            device_.DestroyTexture(res.handle);
        } else {
            device_.DestroyBuffer(res.handle);
        }
    }
    resourcePool_.clear();
    for (const auto& texture : retiredTextures_) device_.DestroyTexture(texture.handle);

    // Cleanup Query Pools
    for (const auto& frame : queryFrames_) {
        if (frame.queryPool != rhi::handles::INVALID_QUERY_POOL)
            device_.DestroyQueryPool(frame.queryPool);
    }
}


void RenderGraph::Clear(u32 acquiredSlot) {
    cpu_stall_audit::BeginGraph();
    cpu_stall_audit::Scope cpuClear("graph.clear");
    if(timestampsEnabled_) {
        if (acquiredSlot == UINT32_MAX) {
            standaloneQueryIndex_ = (standaloneQueryIndex_ + 1) % standaloneQueryCount;
            currentQueryFrameIndex_ = standaloneQueryIndex_;
            querySlotAvailable_ = true;
        } else {
            querySlotAvailable_ = acquiredSlot < queryFrames_.size() - standaloneQueryCount;
            if (querySlotAvailable_) {
                currentQueryFrameIndex_ = standaloneQueryCount + acquiredSlot;
                querySlotAvailable_ = device_.FrameSlotCompletions().CanReuse(
                    acquiredSlot, queryFrames_[currentQueryFrameIndex_].slotSerial);
            }
        }
        ResolveTimestamps();
    }

    passes_.clear();
    resources_.clear();
    resourceMap_.clear();
    activePasses_.clear();
    // Import identity is per-frame bookkeeping (see header): stale entries
    // from previous frames would flag every legitimate re-import of a
    // persistent texture (frame-slot rotation, shadow visibility, ...) as a
    // duplicate and hide real per-frame alias merges.
    importedTextures_.clear();
    importedBuffers_.clear();

    currentFrame_++;
    if (!hasTrackedRecording_) trackedRecordingSlot_ = UINT32_MAX;
    CleanupPool();
    cpu_stall_audit::BuildStart();
}

bool RenderGraph::SubmitTrackedResources(u32 slot) {
    const auto& completions = device_.FrameSlotCompletions();
    if (!hasTrackedRecording_) {
        ConfirmTimestampSubmission(slot);
        return true;
    }
    const auto ticket = slot == trackedRecordingSlot_ && completions.Serial(slot) == trackedRecordingSerial_
        ? trackedSubmissions_.Commit(completions, slot) : 0;
    if (!ticket) {
        QuarantineTrackedResources();
        return false;
    }
    ConfirmTimestampSubmission(slot);
    trackedSlotTickets_[slot] = ticket;
    bool reported = false;
    for (auto& entry : resourcePool_) {
        if (!entry.recorded) continue;
        entry.recorded = false;
        entry.lastSubmission = ticket;
        reported = true;
        if (auditTrackedResources_) {
            PRIMAL_LOG_STREAM(Info, "RG") << "[P3RG] event=submit graph=" << this << " object="
                << entry.handle << " ticket=" << ticket << " slot=" << slot << " slot_serial="
                << device_.FrameSlotCompletions().Serial(slot) << " pending="
                << ticket - trackedSubmissions_.Completed() << std::endl;
        }
    }
    if (!reported && auditTrackedResources_) {
        PRIMAL_LOG_STREAM(Info, "RG") << "[P3RG] event=submit graph=" << this << " ticket=" << ticket
            << " slot=" << slot << " slot_serial=" << device_.FrameSlotCompletions().Serial(slot)
            << " pending=" << ticket - trackedSubmissions_.Completed() << std::endl;
    }
    hasTrackedRecording_ = false;
    return true;
}

void RenderGraph::PollTrackedResources(u32 slot) {
    if (trackedSubmissions_.Poll(device_.FrameSlotCompletions(), slot) && auditTrackedResources_) {
        PRIMAL_LOG_STREAM(Info, "RG") << "[P3RG] event=complete graph=" << this
            << " ticket=" << trackedSubmissions_.Completed() << " slot=" << slot
            << " slot_serial=" << device_.FrameSlotCompletions().Serial(slot)
            << " source=slot_fence" << std::endl;
    }
}

void RenderGraph::CancelTrackedResources() {
    if (querySlotAvailable_ && !queryFrames_[currentQueryFrameIndex_].submitted)
        queryFrames_[currentQueryFrameIndex_].ready = false;
    if (!hasTrackedRecording_) return;
    for (auto& entry : resourcePool_) {
        if (!entry.recorded) continue;
        entry.recorded = false;
        // Backends can advance their layout tracker during recording.
        entry.discarded = true;
    }
    hasTrackedRecording_ = false;
}

void RenderGraph::QuarantineTrackedResources() {
    if (querySlotAvailable_ && !queryFrames_[currentQueryFrameIndex_].submitted)
        queryFrames_[currentQueryFrameIndex_].ready = false;
    if (!hasTrackedRecording_) return;
    trackedCompletionUncertain_ = true;
    for (auto& entry : resourcePool_) {
        if (!entry.recorded) continue;
        entry.recorded = false;
        entry.quarantined = true;
    }
    hasTrackedRecording_ = false;
}

void RenderGraph::CompleteTrackedResourcesAfterWait(bool recordingExecuted) {
    if (recordingExecuted && currentQueryFrameIndex_ >= standaloneQueryCount)
        ConfirmTimestampSubmission(currentQueryFrameIndex_ - standaloneQueryCount);
    trackedCompletionUncertain_ = false;
    const bool advanced = trackedSubmissions_.CompleteLatest(trackedSubmissions_.Submitted(), true);
    for (auto& entry : resourcePool_) {
        if (entry.recorded && !recordingExecuted) entry.discarded = true;
        if (entry.quarantined) entry.discarded = true;
        entry.recorded = false;
        entry.quarantined = false;
    }
    hasTrackedRecording_ = false;
    if (advanced && auditTrackedResources_) {
        PRIMAL_LOG_STREAM(Info, "RG") << "[P3RG] event=complete graph=" << this
            << " ticket=" << trackedSubmissions_.Completed() << " source=confirmed_wait" << std::endl;
    }
}

void RenderGraph::RetireTrackedTexture(rhi::ResourceHandle texture) {
    if (texture == rhi::handles::INVALID_RESOURCE) return;
    const auto ticket = trackedSubmissions_.Submitted();
    retiredTextures_.push_back({texture, ticket});
    if (auditTrackedResources_) {
        PRIMAL_LOG_STREAM(Info, "RG") << "[P3RG] event=retire graph=" << this << " object="
            << texture << " last_ticket=" << ticket << std::endl;
    }
}

void RenderGraph::CleanupPool() {
    if (!trackedCompletionUncertain_) {
        for (size_t i = retiredTextures_.size(); i > 0; --i) {
            const auto& retired = retiredTextures_[i - 1];
            if (retired.ticket > trackedSubmissions_.Completed()) continue;
            if (auditTrackedResources_) {
                PRIMAL_LOG_STREAM(Info, "RG") << "[P3RG] event=release graph=" << this
                    << " object=" << retired.handle << " last_ticket=" << retired.ticket
                    << " completed_ticket=" << trackedSubmissions_.Completed() << std::endl;
            }
            device_.DestroyTexture(retired.handle);
            retiredTextures_.erase_unordered(i - 1);
        }
    }
    // Keep resources for some frames to reduce thrashing
    const u64 kKeepFrames = 3;

    // Dawn/WebGPU: DestroyTexture is immediate (no GPU fence defer).
    // Destroying pooled textures while GPU still references them corrupts
    // the DawnTexture free list. Since all passes run every frame with
    // fixed parameters, the pool stabilizes quickly — just keep everything.
    bool isDawn = (device_.GetPlatform() == rhi::RHIPlatform::Dawn);

    // Destroy expired resources and compact the pool using move-assignment.
    // utl::vector::erase() uses memcpy internally, which is UB for
    // PooledResource (contains TextureDesc with std::string).
    size_t writeIdx = 0;
    for (size_t readIdx = 0; readIdx < resourcePool_.size(); ++readIdx) {
        const auto& entry = resourcePool_[readIdx];
        const bool expired = currentFrame_ - entry.lastUsedFrame > kKeepFrames;
        const bool safe = entry.submissionTracked
            ? !entry.recorded && !entry.quarantined && entry.lastSubmission <= trackedSubmissions_.Completed()
            : !isDawn;
        if (safe && (expired || entry.discarded)) {
            if (entry.submissionTracked && auditTrackedResources_) {
                PRIMAL_LOG_STREAM(Info, "RG") << "[P3RG] event=release graph=" << this
                    << " object=" << entry.handle << " last_ticket=" << entry.lastSubmission
                    << " completed_ticket=" << trackedSubmissions_.Completed() << std::endl;
            }
            if (auto* record = p0rg::Match(this))
                record->evictions.push_back({resourcePool_[readIdx].handle, resourcePool_[readIdx].isTexture});
            if (resourcePool_[readIdx].isTexture) {
                device_.DestroyTexture(resourcePool_[readIdx].handle);
            } else {
                device_.DestroyBuffer(resourcePool_[readIdx].handle);
            }
        } else {
            if (writeIdx != readIdx) {
                resourcePool_[writeIdx] = std::move(resourcePool_[readIdx]);
            }
            ++writeIdx;
        }
    }
    // Shrink to actual size by erasing trailing elements from the end
    while (resourcePool_.size() > writeIdx) {
        resourcePool_.erase_unordered(resourcePool_.size() - 1);
    }
}

// T1.1 (C2): one physical resource = one RG import identity per frame.
// Duplicate imports under different names used to hide cross-identity RAW
// dependencies from the scheduler. Since P0-B the graph merges alias imports
// onto the existing identity instead of creating a second, blind one —
// Read/Write declarations from every alias land on the same resource state,
// so producer/consumer edges and barriers stay visible.
RGResourceHandle RenderGraph::ResolveImportIdentity(const ImportMap& imports, const std::string& name,
                                                        rhi::ResourceHandle resource) {
    auto it = imports.find(resource);
    if (it == imports.end()) {
        return kInvalidRGResourceHandle;
    }
    if (std::getenv("PRIMAL_RG_STRICT_IMPORT")) {
        static thread_local std::unordered_set<std::string> traced;
        std::string key = name + "#" + std::to_string(resource);
        if (traced.insert(std::move(key)).second) {
            PRIMAL_LOG_STREAM(Info, "RG")
                << "[RG] Import alias '" << name << "' merged onto identity "
                << it->second.index << " for rhi resource " << resource
                << std::endl;
        }
    }
    return it->second;
}

RGResourceHandle RenderGraph::ImportResource(const std::string& name, rhi::ResourceHandle resource,
                                              rhi::ResourceState initialState) {
    RGResourceHandle existing = ResolveImportIdentity(importedTextures_, name, resource);
    if (existing.IsValid()) {
        resourceMap_[name] = existing;
        return existing;
    }
    RGResourceHandle handle = {static_cast<u32>(resources_.size() + 1), 0};
    importedTextures_.emplace(resource, handle);
    auto rgResource = std::make_unique<RenderGraphResource>(name, handle, RGResourceType::Unknown);
    rgResource->SetImportedResource(resource);
    rgResource->SetInitialState(initialState);


    resources_.push_back(std::move(rgResource));
    resourceMap_[name] = handle;
    return handle;
}

RGResourceHandle RenderGraph::ImportTexture(const std::string& name, rhi::ResourceHandle resource,
                                             const rhi::TextureDesc& desc,
                                             rhi::ResourceState initialState) {
    RGResourceHandle existing = ResolveImportIdentity(importedTextures_, name, resource);
    if (existing.IsValid()) {
        resourceMap_[name] = existing;
        return existing;
    }
    RGResourceHandle handle = {static_cast<u32>(resources_.size() + 1), 0};
    importedTextures_.emplace(resource, handle);
    auto rgResource = std::make_unique<RenderGraphTexture>(name, handle, desc);
    rgResource->SetImportedResource(resource);
    rgResource->AddFlag(RGResourceFlags::Imported);
    rgResource->SetInitialState(initialState);


    resources_.push_back(std::move(rgResource));
    resourceMap_[name] = handle;
    return handle;
}

RGResourceHandle RenderGraph::ImportBuffer(const std::string& name, rhi::ResourceHandle resource,
                                            const rhi::BufferDesc& desc,
                                            rhi::ResourceState initialState) {
    RGResourceHandle existing = ResolveImportIdentity(importedBuffers_, name, resource);
    if (existing.IsValid()) {
        resourceMap_[name] = existing;
        return existing;
    }
    RGResourceHandle handle = {static_cast<u32>(resources_.size() + 1), 0};
    importedBuffers_.emplace(resource, handle);
    auto rgResource = std::make_unique<RenderGraphBuffer>(name, handle, desc);
    rgResource->SetImportedResource(resource);
    rgResource->AddFlag(RGResourceFlags::Imported);
    rgResource->SetInitialState(initialState);

    resources_.push_back(std::move(rgResource));
    resourceMap_[name] = handle;
    return handle;
}

RGResourceHandle RenderGraph::CreateTexture(const std::string& name, const rhi::TextureDesc& desc) {
    RGResourceHandle handle = {static_cast<u32>(resources_.size() + 1), 0};
    if (desc.size.x >= 1000 && desc.size.y >= 500) {
        static int rgTexDbg = 0;
        if (rgTexDbg < 40) { ++rgTexDbg;
            PRIMAL_LOG_STREAM(Info, "RG") << "[RG_TEX] handle=" << handle.index << " name=" << name
                      << " usage=" << (int)desc.usage << " " << desc.size.x << "x" << desc.size.y << std::endl;
        }
    }
    auto rgResource = std::make_unique<RenderGraphTexture>(name, handle, desc);
    rgResource->AddFlag(RGResourceFlags::Transient);
    
    resources_.push_back(std::move(rgResource));
    resourceMap_[name] = handle;
    return handle;
}

RGResourceHandle RenderGraph::CreateBuffer(const std::string& name, const rhi::BufferDesc& desc) {
    RGResourceHandle handle = {static_cast<u32>(resources_.size() + 1), 0};
    auto rgResource = std::make_unique<RenderGraphBuffer>(name, handle, desc);
    rgResource->AddFlag(RGResourceFlags::Transient);

    resources_.push_back(std::move(rgResource));
    resourceMap_[name] = handle;
    return handle;
}

RenderGraphResource* RenderGraph::GetResource(RGResourceHandle handle) {
    if (handle.index == 0 || handle.index > resources_.size()) {
        return nullptr;
    }
    return resources_[handle.index - 1].get();
}

void RenderGraph::RegisterResourceRead(RenderGraphPass* pass, RGResourceHandle handle, rhi::ResourceState state) {
    auto* resource = GetResource(handle);
    if (resource) {
        pass->AddInput(resource, state);
    }
}

void RenderGraph::RegisterResourceWrite(RenderGraphPass* pass, RGResourceHandle handle, rhi::ResourceState state) {
    auto* resource = GetResource(handle);
    if (resource) {
        pass->AddOutput(resource, state);
        resource->SetProducer(pass);
    }
}

void RenderGraph::MarkAsOutput(RGResourceHandle handle) {
    auto* resource = GetResource(handle);
    if (resource) {
        resource->AddFlag(RGResourceFlags::Output);
    }
}

void RenderGraph::Compile() {
    cpu_stall_audit::BuildEnd();
    p0rg::CompileTimer captureTime(this);
    cpu_stall_audit::Scope cpuCompile("graph.compile");
    cpu_timing::Scope graphTiming(cpu_timing::Stage::Compile);
    // 1. 剔除未使用的 Pass
    CullPasses();

    // 2. 计算资源生命周期
    CalculateResourceLifetimes();

    // 3. 分配资源
    AllocateResources();

    // 4. 插入 Barriers
    InsertBarriers();

    // All render graph culling, allocation and synchronization above are
    // production work. Only the following diagnostic query work is optional.
    if (!timestampsEnabled_ || !querySlotAvailable_) return;
    // 5. 准备 Timestamp Query Pool
    auto& currentFrameData = queryFrames_[currentQueryFrameIndex_];
    currentFrameData.recordingSequence = ++timestampRecordingSequence_;
    currentFrameData.submitted = currentQueryFrameIndex_ < standaloneQueryCount;
    if (!currentFrameData.submitted)
        currentFrameData.slotSerial = device_.FrameSlotCompletions().Serial(currentQueryFrameIndex_ - standaloneQueryCount);
    u32 requiredQueries = static_cast<u32>(activePasses_.size() * 2);
    // A separate tail of the existing pool is read after the same confirmed
    // slot. An incomplete stage trace must not invalidate the regular markers.
    static const bool traceEncoders = cpu_stall_audit::Flag("PRIMAL_METAL_ENCODER_TIMING");
    auto& trace = currentFrameData.encoders;
    trace.first = trace.next = 0;
    if (traceEncoders && currentQueryFrameIndex_ >= standaloneQueryCount &&
        cpu_stall_audit::state.active && cpu_stall_audit::Timing() &&
        device_.GetPlatform() == rhi::RHIPlatform::Metal && rhi::EncoderTimestamps::bindMetal) {
        trace.ranges.clear();
        trace.frame = cpu_stall_audit::state.frame;
        trace.graph = cpu_stall_audit::state.graph;
        trace.epoch = cpu_stall_audit::state.scene_epoch;
        trace.complete = true;
        trace.first = trace.next = requiredQueries;
        // Budget four encoder pairs per pass across the graph. Never grow
        // a query pool once recording has started.
        requiredQueries += static_cast<u32>(activePasses_.size()) * 8;
    }

    // 记录 Pass Names
    currentFrameData.passes.clear();
    currentFrameData.passes.reserve(activePasses_.size());
    for(auto* pass : activePasses_) {
        currentFrameData.passes.push_back({pass->GetName()});
    }

    // 检查并创建/重建 QueryPool
    if (requiredQueries > 0) {
        if (currentFrameData.queryPool == rhi::handles::INVALID_QUERY_POOL || currentFrameData.capacity < requiredQueries) {
            if (currentFrameData.queryPool != rhi::handles::INVALID_QUERY_POOL) {
                device_.DestroyQueryPool(currentFrameData.queryPool);
            }

            u32 newCapacity = std::max(requiredQueries, 64u); // 最小 64，避免频繁重建
            // 向上取整到 64 的倍数
            newCapacity = (newCapacity + 63) & ~63;

            rhi::QueryPoolDesc desc;
            desc.type = rhi::QueryType::Timestamp;
            desc.queryCount = newCapacity;
            currentFrameData.queryPool = device_.CreateQueryPool(desc);
            currentFrameData.capacity = newCapacity;
        }
    }
    currentFrameData.ready = false;
}

void RenderGraph::CullPasses() {
    std::stack<RenderGraphPass*> passStack;
    std::unordered_set<RenderGraphPass*> visited;

    // 1. 标记所有 Pass 为剔除状态
    for (auto& pass : passes_) {
        pass->SetCulled(true);
    }
    activePasses_.clear();

    // 2. 收集根节点 Pass
    for (auto& pass : passes_) {
        bool isRoot = pass->HasSideEffect();
        
        if (!isRoot) {
            for (const auto& output : pass->GetOutputs()) {
                auto* resource = output.resource;
                if (HasFlag(resource->GetFlags(), RGResourceFlags::Output) ||
                    HasFlag(resource->GetFlags(), RGResourceFlags::Imported)) {
                    isRoot = true;
                    break;
                }
            }
        }

        if (isRoot) {
            passStack.push(pass.get());
        }
    }

    // 3. 遍历依赖图
    while (!passStack.empty()) {
        auto* pass = passStack.top();
        passStack.pop();

        if (visited.count(pass)) {
            continue;
        }
        visited.insert(pass);

        // 标记为活跃
        pass->SetCulled(false);

        // 遍历输入资源，将生产者 Pass 加入栈
        for (const auto& input : pass->GetInputs()) {
            auto* resource = input.resource;
            auto* producer = resource->GetProducer();
            if (producer && !visited.count(producer)) {
                passStack.push(producer);
            }
        }
    }

    // 4. 构建 activePasses_ 列表 (保持原有拓扑顺序)
    for (auto& pass : passes_) {
        if (!pass->IsCulled()) {
            activePasses_.push_back(pass.get());
        }
    }
}

void RenderGraph::CalculateResourceLifetimes() {
    for (auto* pass : activePasses_) {
        for (const auto& input : pass->GetInputs()) {
            auto* resource = input.resource;
            if (!resource->GetFirstPass()) {
                resource->SetFirstPass(pass);
            }
            resource->SetLastPass(pass);
        }
        for (const auto& output : pass->GetOutputs()) {
            auto* resource = output.resource;
            if (!resource->GetFirstPass()) {
                resource->SetFirstPass(pass);
            }
            resource->SetLastPass(pass);
        }
    }
}



// Helper to check texture compatibility
static bool IsCompatible(const rhi::TextureDesc& a, const rhi::TextureDesc& b) {
    return a.size.x == b.size.x &&
           a.size.y == b.size.y &&
           a.size.z == b.size.z &&
           a.mipLevels == b.mipLevels &&
           a.arraySize == b.arraySize &&
           a.format == b.format &&
           a.type == b.type &&
           a.usage == b.usage &&
           a.memoryUsage == b.memoryUsage;
}

// Helper to check buffer compatibility
static bool IsCompatible(const rhi::BufferDesc& a, const rhi::BufferDesc& b) {
    return a.size == b.size &&
           a.type == b.type &&
           a.usage == b.usage &&
           a.memoryUsage == b.memoryUsage &&
           a.bindFlags == b.bindFlags;
}

void RenderGraph::AllocateResources() {
    // 1. Build Pass Index Map for O(1) lookup
    std::unordered_map<RenderGraphPass*, u32> passIndexMap;
    for (u32 i = 0; i < activePasses_.size(); ++i) {
        passIndexMap[activePasses_[i]] = i;
    }

    // 2. Build Allocation/Deallocation Events
    // resourcesStartingAt[i] contains resources that are FIRST used in pass i
    // resourcesEndingAt[i] contains resources that are LAST used in pass i
    utl::vector<utl::vector<RenderGraphResource*>> resourcesStartingAt(activePasses_.size());
    utl::vector<utl::vector<RenderGraphResource*>> resourcesEndingAt(activePasses_.size());

    for (const auto& resource : resources_) {
        // Only manage transient resources that are not imported
        if (!HasFlag(resource->GetFlags(), RGResourceFlags::Transient) || 
            HasFlag(resource->GetFlags(), RGResourceFlags::Imported)) {
            continue;
        }
        
        // If resource is not used, skip
        if (!resource->GetFirstPass()) continue;

        u32 startIdx = passIndexMap[resource->GetFirstPass()];
        u32 endIdx = passIndexMap[resource->GetLastPass()];

        resourcesStartingAt[startIdx].push_back(resource.get());
        resourcesEndingAt[endIdx].push_back(resource.get());
    }

    // 3. Track pool usage for current frame
    // poolLocked[k] == true means resourcePool_[k] is assigned to a resource in the current active interval
    utl::vector<bool> poolLocked(resourcePool_.size(), false);

    // 4. Simulate Execution to Allocate Resources with Aliasing
    for (u32 i = 0; i < activePasses_.size(); ++i) {
        // A. Allocate resources starting at this pass
        for (auto* res : resourcesStartingAt[i]) {
            int foundIdx = -1;

            if (auto* tex = dynamic_cast<RenderGraphTexture*>(res)) {
                const bool tracked = HasFlag(tex->GetFlags(), RGResourceFlags::SubmissionTracked);
                for (size_t k = 0; k < resourcePool_.size(); ++k) {
                    const auto& entry = resourcePool_[k];
                    if (!poolLocked[k] && entry.isTexture && entry.submissionTracked == tracked &&
                        !entry.recorded && !entry.quarantined && !entry.discarded &&
                        entry.lastSubmission <= trackedSubmissions_.Completed() &&
                        IsCompatible(entry.texDesc, tex->GetDesc())) {
                        foundIdx = static_cast<int>(k);
                        break;
                    }
                }
                
                if (foundIdx != -1) {
                    // Reuse existing
                    poolLocked[foundIdx] = true;
                    resourcePool_[foundIdx].lastUsedFrame = currentFrame_;
                    tex->SetPhysicalHandle(resourcePool_[foundIdx].handle);
                } else {
                    // Create new
                    rhi::ResourceHandle handle = device_.CreateTexture(tex->GetDesc());
                    // P0-B（validation 预热瞬态定位）: 新物理纹理立即 prime 到
                    // SRO——瞬态纹理在被 RG 声明触达前就可能被 raw descriptor
                    // 绑成 SampledImage（承诺 SHADER_READ_ONLY）；池预热期
                    // （kKeepFrames=3）首帧绑定早于首次转换会产生
                    // "expects SRO, actual UNDEFINED"。非 Vulkan 平台为 no-op。
                    if (handle == rhi::handles::INVALID_RESOURCE) {
                        // 分配失败若静默，下游 BeginRenderPass 会拿到 INVALID
                        // 物理句柄构造出畸形 render pass（Vulkan validation 崩溃
                        // / 黑屏，2026-09-02 排查记录）。
                        static bool s_allocFailLogged = false;
                        if (!s_allocFailLogged) {
                            s_allocFailLogged = true;
                            PRIMAL_LOG_STREAM(Error, "RG") << "Texture allocation failed for "
                                << tex->GetName() << std::endl;
                        }
                        continue;
                    }
                    // A fully graph-declared texture transitions on its first use.
                    // Avoid a synchronous priming submission on the recording path.
                    if (!tracked) device_.PrimeTextureLayout(handle);

                    PooledResource pooled{handle, tex->GetDesc(), {}, currentFrame_, true, tracked};
                    
                    resourcePool_.push_back(pooled);
                    poolLocked.push_back(true);
                    
                    tex->SetPhysicalHandle(handle);
                }
            } else if (auto* buf = dynamic_cast<RenderGraphBuffer*>(res)) {
                // Find compatible free buffer in pool
                for(size_t k = 0; k < resourcePool_.size(); ++k) {
                    if (!poolLocked[k] && !resourcePool_[k].isTexture && 
                        IsCompatible(resourcePool_[k].bufDesc, buf->GetDesc())) {
                        foundIdx = static_cast<int>(k);
                        break;
                    }
                }
                
                if (foundIdx != -1) {
                    // Reuse existing
                    poolLocked[foundIdx] = true;
                    resourcePool_[foundIdx].lastUsedFrame = currentFrame_;
                    buf->SetPhysicalHandle(resourcePool_[foundIdx].handle);
                } else {
                    // Create new
                    rhi::ResourceHandle handle = device_.CreateBuffer(buf->GetDesc());
                    if (handle == rhi::handles::INVALID_RESOURCE) continue;

                    PooledResource pooled{
                        handle,
                        {},
                        buf->GetDesc(),
                        static_cast<u32>(currentFrame_),
                        false
                    };
                    
                    resourcePool_.push_back(pooled);
                    poolLocked.push_back(true);
                    
                    buf->SetPhysicalHandle(handle);
                }
            }
            if (auto* record = p0rg::Match(this))
                record->assignments.push_back({res->GetHandle().index, foundIdx != -1});
        }

        // B. Release resources ending at this pass (make available for reuse in SAME frame)
        for (auto* res : resourcesEndingAt[i]) {
            const auto handle = res->GetPhysicalHandle();
            const bool texture = res->GetType() == RGResourceType::Texture;
            for (size_t k = 0; k < resourcePool_.size(); ++k) {
                if (resourcePool_[k].isTexture == texture && resourcePool_[k].handle == handle) {
                    poolLocked[k] = false; // Unlock
                    break;
                }
            }
        }
    }
}

void RenderGraph::InsertBarriers() {
    // Buffers and textures can occupy separate numeric handle spaces.
    using StateMap = std::unordered_map<rhi::ResourceHandle, rhi::ResourceState>;
    StateMap textureStates;
    StateMap bufferStates;
    StateMap untypedImportStates;
    const auto stateMap = [&](const RenderGraphResource& resource) -> StateMap& {
        switch (resource.GetType()) {
            case RGResourceType::Texture: return textureStates;
            case RGResourceType::Buffer: return bufferStates;
            default: return untypedImportStates;
        }
    };

    for (const auto& resource : resources_) {
        if (HasFlag(resource->GetFlags(), RGResourceFlags::Imported) &&
            resource->GetPhysicalHandle() != rhi::handles::INVALID_RESOURCE) {
            stateMap(*resource).try_emplace(resource->GetPhysicalHandle(), resource->GetInitialState());
        }
    }

    for (auto* pass : activePasses_) {
        const auto transition = [&](const auto& access, bool write) {
            const auto handle = access.resource->GetPhysicalHandle();
            if (handle == rhi::handles::INVALID_RESOURCE) return;
            auto& state = stateMap(*access.resource).try_emplace(handle, rhi::ResourceState::Unknown).first->second;
            if (state != access.state || (write && state == rhi::ResourceState::UnorderedAccess)) {
                rhi::ResourceBarrier barrier{};
                barrier.resource = handle;
                if (access.resource->GetType() == RGResourceType::Buffer)
                    barrier.resourceType = rhi::ResourceType::Buffer;
                else if (access.resource->GetType() == RGResourceType::Texture)
                    barrier.resourceType = rhi::ResourceType::Texture;
                barrier.beforeState = state;
                barrier.afterState = access.state;
                barrier.subresource = rhi::RHI_ALL_SUBRESOURCES;
                barrier.queueFamily = 0xFFFFFFFF;
                pass->AddBarrier(barrier);
            }
            state = access.state;
        };
        for (const auto& input : pass->GetInputs()) transition(input, false);
        for (const auto& output : pass->GetOutputs()) transition(output, true);
    }
}

void RenderGraph::Execute(rhi::RHICommandBuffer* cmdBuffer) {
    (void)ExecuteChecked(cmdBuffer);
}

bool RenderGraph::ExecuteChecked(rhi::RHICommandBuffer* cmdBuffer) {
    return ExecuteChecked(cmdBuffer, 0, {});
}

bool RenderGraph::ExecuteChecked(rhi::RHICommandBuffer* cmdBuffer, size_t prefixPasses,
                                 const ContinueRecording& resume) {
    if (!cmdBuffer || (prefixPasses && (!resume || prefixPasses >= activePasses_.size()))) return false;
    if (hasTrackedRecording_ || trackedCompletionUncertain_) return false;
    // A different Trace texture does not protect the same slot's descriptors or constants.
    if (trackedRecordingSlot_ < trackedSlotTickets_.size() &&
        trackedSlotTickets_[trackedRecordingSlot_] > trackedSubmissions_.Completed()) return false;
    for (const auto& resource : resources_) {
        const auto flags = resource->GetFlags();
        if (HasFlag(flags, RGResourceFlags::Imported) && HasFlag(flags, RGResourceFlags::SubmissionTracked) &&
            resource->GetFirstPass()) {
            hasTrackedRecording_ = true;
            break;
        }
    }
    for (auto& entry : resourcePool_) {
        if (!entry.submissionTracked || entry.lastUsedFrame != currentFrame_) continue;
        entry.recorded = true;
        hasTrackedRecording_ = true;
    }
    if (hasTrackedRecording_)
        trackedRecordingSerial_ = device_.FrameSlotCompletions().Serial(trackedRecordingSlot_);
    auto* record = p0rg::Match(this);
    if (record) {
        record->captureBase = lumencompare::items.size();
        record->encodeStart = p0rg::Clock::now();
    }
    cpu_stall_audit::Scope cpuExecute("graph.execute");
    cpu_timing::Scope graphTiming(cpu_timing::Stage::Encode);
    // F0-11: 中立入口（未注册后端 = nullptr = no-op，同旧平台门）。
    rhi::pass_timestamp::Entry* const timestampAudit = rhi::pass_timestamp::GetEntry();
    if (timestampAudit) timestampAudit->Graph(cmdBuffer);

    auto& currentFrameData = queryFrames_[currentQueryFrameIndex_];
    rhi::QueryPoolHandle queryPool = currentFrameData.queryPool;
    const bool enableTimestamp = timestampsEnabled_ && querySlotAvailable_ &&
                                 queryPool != rhi::handles::INVALID_QUERY_POOL;
    // Metal and D3D12 consume RenderPassDesc timestamp indices. Vulkan
    // needs explicit writes outside each render pass, including graphics.
    const bool timestampInRenderPass = device_.GetPlatform() != rhi::RHIPlatform::Vulkan;

    // T4.6.5 part 24.2 (B6 fix): Vulkan spec requires queries to be reset
    // between uses. Pool is reused across frames (rebuilt only on capacity
    // growth at line 200); without per-frame reset, every frame after the
    // first fires VUID-vkCmdWriteTimestamp-None-00830. GPU-side vkCmdResetQueryPool
    // recorded into the cmd buffer is more reliable than CPU-side vkResetQueryPool
    // on MoltenVK + validation layer. No-op on Metal/Dawn (empty base virtual).
    if (enableTimestamp) {
        cmdBuffer->ResetQueryPool(queryPool, 0, currentFrameData.capacity);
    }

    for (size_t i = 0; i < activePasses_.size(); ++i) {
        auto* pass = activePasses_[i];
        if (record) record->pass = static_cast<u32>(i + 1);
        
        // std::cout << "RenderGraph: Preparing Pass " << pass->GetName() << std::endl;

        bool hasRenderPass = pass->GetRenderPassDesc().has_value();
        const int timestampAuditIndex=timestampAudit
            ?timestampAudit->BeginPass(cmdBuffer,pass->GetName().c_str(),hasRenderPass)
            :-1;

        // 1. Write Begin Timestamp
        // Only write manually if NOT using RenderPass (RenderPass handles it via desc to support Apple Silicon)
        if (enableTimestamp && (!hasRenderPass || !timestampInRenderPass)) {
            cmdBuffer->WriteTimestamp(queryPool, static_cast<u32>(i * 2));
        }

        auto& trace = currentFrameData.encoders;
        const bool tracePass = enableTimestamp && trace.first != 0;
        if (tracePass) {
            trace.pool = queryPool;
            trace.capacity = currentFrameData.capacity;
            trace.pass = static_cast<u32>(i);
            trace.encoder = 0;
            rhi::EncoderTimestamps::bindMetal(cmdBuffer, &trace);
        }

        // 执行 Pre-Pass Barriers
        const auto& barriers = pass->GetBarriers();
        if (!barriers.empty()) {
            // std::cout << "RenderGraph: Inserting Barriers for " << pass->GetName() << std::endl;
            cmdBuffer->InsertBarrier(barriers.data(), static_cast<u32>(barriers.size()));
        }

        // 处理自动 RenderPass Begin/End
        if (hasRenderPass) {
            // std::cout << "RenderGraph: BeginRenderPass for " << pass->GetName() << std::endl;
            const auto& rgDesc = pass->GetRenderPassDesc().value();
            rhi::RenderPassDesc desc;
            
            // 转换 Color Attachments
            desc.colorAttachments.resize(rgDesc.colors.size());
            for (size_t k = 0; k < rgDesc.colors.size(); ++k) {
                const auto& src = rgDesc.colors[k];
                auto& dst = desc.colorAttachments[k];
                
                auto* res = GetResource(src.texture);
                if (res) {
                    dst.texture = res->GetPhysicalHandle();
                }
                dst.mipLevel = src.level;
                dst.arrayLayer = src.slice; // Assuming slice maps to arrayLayer
                dst.loadOp = src.loadOp;
                dst.storeOp = src.storeOp;
                dst.clearValue = src.clearColor;
            }
            
            // 转换 Depth/Stencil Attachment
            if (rgDesc.depthStencil.texture.IsValid()) {
                auto* res = GetResource(rgDesc.depthStencil.texture);
                if (res) {
                    desc.depthAttachment.texture = res->GetPhysicalHandle();
                    desc.stencilAttachment.texture = res->GetPhysicalHandle(); // Same texture for depth/stencil
                }
                desc.depthAttachment.mipLevel = rgDesc.depthStencil.level;
                desc.depthAttachment.arrayLayer = rgDesc.depthStencil.slice;
                desc.depthAttachment.loadOp = rgDesc.depthStencil.depthLoadOp;
                desc.depthAttachment.storeOp = rgDesc.depthStencil.depthStoreOp;
                desc.depthAttachment.clearValue = rhi::ClearValue{ math::v4{ static_cast<float>(rgDesc.depthStencil.clearDepth), 0.f, 0.f, 1.f } }; // Depth clear value
                
                desc.stencilAttachment.mipLevel = rgDesc.depthStencil.level;
                desc.stencilAttachment.arrayLayer = rgDesc.depthStencil.slice;
                desc.stencilAttachment.loadOp = rgDesc.depthStencil.stencilLoadOp;
                desc.stencilAttachment.storeOp = rgDesc.depthStencil.stencilStoreOp;
                desc.stencilAttachment.clearValue = rhi::ClearValue{ math::v4{ 1.0f, static_cast<float>(rgDesc.depthStencil.clearStencil), 0.f, 1.f } }; // Stencil clear value
            }

            // Set Multi-View / Layered Rendering
            desc.renderTargetArrayLength = rgDesc.renderTargetArrayLength;

            // Timestamp in RenderPass (Metal optimization)
            if (enableTimestamp && timestampInRenderPass) {
                desc.enableTimestamp = true;
                desc.timestampQueryPool = queryPool;
                desc.beginTimestampIndex = static_cast<u32>(i * 2);
                desc.endTimestampIndex = static_cast<u32>(i * 2 + 1);
            }

            // Begin RenderPass
            cmdBuffer->BeginRenderPass(desc);
            // std::cout << "RenderGraph: BeginRenderPass Done" << std::endl;
        }

        // std::cout << "RenderGraph: Executing Pass " << pass->GetName() << std::endl;
        RenderGraphContext context;
        context.cmdBuffer = cmdBuffer;
        context.graph = this;
        { cpu_stall_audit::Scope cpuPass(pass->GetName().c_str()); pass->Execute(context); }
        if (enableTimestamp)
            currentFrameData.passes[i].noDispatch = !hasRenderPass && context.HasNoDispatch();

        if (hasRenderPass) {
            cmdBuffer->EndRenderPass();
        }

        if (tracePass) rhi::EncoderTimestamps::bindMetal(cmdBuffer, nullptr);

        if (context.HasFailed()) {
            // End the pass audit even though its writes cannot be consumed.
            // Never run capture readbacks, end timestamps, or downstream passes
            // after a producer reports invalid output.
            if (timestampAudit) timestampAudit->EndPass(cmdBuffer, timestampAuditIndex);
            if (enableTimestamp) currentFrameData.ready = false;
            if (record) {
                record->encodeNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    p0rg::Clock::now() - record->encodeStart).count();
            }
            return false;
        }

        lumencompare::AfterPass(device_, cmdBuffer, *pass);
        if (timestampAudit) timestampAudit->EndPass(cmdBuffer,timestampAuditIndex);

        if (enableTimestamp && (!hasRenderPass || !timestampInRenderPass)) {
            cmdBuffer->WriteTimestamp(queryPool, static_cast<u32>(i * 2 + 1));
        }
        // EndRenderPass, readbacks and the end timestamp all belong to the
        // producer. The consumer's barriers use the new command below.
        if (i + 1 == prefixPasses) {
            cmdBuffer = resume();
            if (!cmdBuffer) {
                if (enableTimestamp) currentFrameData.ready = false;
                return false;
            }
        }
    }

    if (enableTimestamp) {
        currentFrameData.ready = true;
    }
    if (record) {
        record->encodeNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
            p0rg::Clock::now() - record->encodeStart).count();
        p0rg::Publish(*record, device_, resourcePool_, currentFrame_);
    }
    return true;
}


// Helper for Debug
static std::string GetResourceStateString(rhi::ResourceState state) {
    switch (state) {
        case rhi::ResourceState::Unknown: return "Unknown";
        case rhi::ResourceState::General: return "General";
        case rhi::ResourceState::ShaderResource: return "ShaderResource";
        case rhi::ResourceState::RenderTarget: return "RenderTarget";
        case rhi::ResourceState::DepthStencilReadOnly: return "DepthStencilReadOnly";
        case rhi::ResourceState::DepthStencil: return "DepthStencil";
        case rhi::ResourceState::UnorderedAccess: return "UnorderedAccess";
        case rhi::ResourceState::CopyDest: return "CopyDest";
        case rhi::ResourceState::CopySource: return "CopySource";
        case rhi::ResourceState::Present: return "Present";
        default: return "Unknown";
    }
}

std::string RenderGraph::DumpGraphViz() const {
    std::stringstream ss;
    ss << "digraph RenderGraph {\n";
    ss << "  rankdir=LR;\n";
    ss << "  node [shape=box, style=filled, fontname=\"Helvetica\"];\n";

    // Passes
    for (const auto* pass : activePasses_) {
        std::string color = "lightgrey";
        switch (pass->GetCategory()) {
            case RGPassCategory::Visibility: color = "lightblue"; break;
            case RGPassCategory::Depth: color = "lightcyan"; break;
            case RGPassCategory::Main: color = "lightgreen"; break;
            case RGPassCategory::Lighting: color = "yellow"; break;
            case RGPassCategory::PostProcess: color = "orange"; break;
            case RGPassCategory::UI: color = "pink"; break;
            case RGPassCategory::Present: color = "red"; break;
            default: break;
        }
        ss << "  \"" << pass->GetName() << "\" [fillcolor=\"" << color << "\"];\n";
    }

    // Resources and Edges
    for (const auto* pass : activePasses_) {
        // Inputs
        for (const auto& input : pass->GetInputs()) {
            auto* res = input.resource;
            ss << "  \"" << res->GetName() << "\" -> \"" << pass->GetName() << "\" [label=\"" << GetResourceStateString(input.state) << "\"];\n";
            ss << "  \"" << res->GetName() << "\" [shape=ellipse, fillcolor=white];\n";
        }
        // Outputs
        for (const auto& output : pass->GetOutputs()) {
            auto* res = output.resource;
            ss << "  \"" << pass->GetName() << "\" -> \"" << res->GetName() << "\" [label=\"" << GetResourceStateString(output.state) << "\"];\n";
            ss << "  \"" << res->GetName() << "\" [shape=ellipse, fillcolor=white];\n";
        }
    }

    ss << "}\n";
    return ss.str();
}

void RenderGraph::ConfirmTimestampSubmission(u32 slot) {
    if (!timestampsEnabled_ || !querySlotAvailable_ || currentQueryFrameIndex_ < standaloneQueryCount ||
        slot != currentQueryFrameIndex_ - standaloneQueryCount) return;
    auto& recording = queryFrames_[currentQueryFrameIndex_];
    recording.submitted = recording.ready && device_.FrameSlotCompletions().Serial(slot) == recording.slotSerial;
}

void RenderGraph::ResolveTimestamps() {
    if(!timestampsEnabled_)return;
    timestampResultsFresh_ = false;
    timestampQueryReadOk_ = false;
    timestampQueryReadCpuMs_ = -1.0;
    timestampReadMin_ = timestampReadMax_ = 0;
    timestampPreviousBound_ = timestampLastTickBound_;
    if (!querySlotAvailable_) return;
    auto& frameData = queryFrames_[currentQueryFrameIndex_];
    const bool readable = frameData.ready && frameData.submitted;
    frameData.ready = false;
    if (!readable || frameData.queryPool == rhi::handles::INVALID_QUERY_POOL) return;

    u32 passCount = static_cast<u32>(frameData.passes.size());
    if (passCount == 0) return;

    utl::vector<u64> results(passCount * 2);
    // 使用 0 作为 offset (假设 RHI 实现正确处理)
    // 注意：GetQueryPoolResults 是我们刚添加到 RHIDevice 的接口
    static const bool timingEnabled = [] { const char* e=std::getenv("PRIMAL_FRAME_TIMING");return e && std::strcmp(e,"1")==0; }();
    const auto queryStart = timingEnabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool readOk = device_.GetQueryPoolResults(frameData.queryPool, 0, passCount * 2, results.data(), sizeof(u64));
    if (timingEnabled) timestampQueryReadCpuMs_ =
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-queryStart).count();
    timestampQueryReadOk_ = readOk;
    // A failed read may have written only part of the buffer. Keep the last
    // accepted results for diagnostics without marking them fresh.
    if (!readOk) return;
    // Publish only complete, monotonically newer query ranges. Duplicate
    // pass names represent multiple invocations and their durations are summed.
    {
        std::unordered_map<std::string, double> times;
        utl::vector<std::string> noDispatch;
        const double timestampPeriod = device_.GetTimestampPeriod();
        // The engine uses fast-math. Inspect IEEE bits so NaN/Inf cannot be optimized away.
        const auto positiveFinite = [](double x) {
            const u64 bits = std::bit_cast<u64>(x);
            return bits > 0 && bits < 0x7ff0000000000000ULL;
        };
        bool valid = positiveFinite(timestampPeriod);
        
        for (u32 i = 0; i < passCount; ++i) {
            const u64 start = results[2 * i];
            const u64 end = results[2 * i + 1];
            const auto& pass = frameData.passes[i];
            if (!start || end < start || (end == start && !pass.noDispatch)) {
                if (timingEnabled) {
                    static thread_local std::unordered_set<std::string> reported;
                    if (reported.insert(pass.name).second)
                        PRIMAL_LOG_STREAM(Warn, "Render") << "[RG-Perf] invalid pair pass=" << pass.name
                            << " sequence=" << frameData.recordingSequence << " query=" << 2 * i
                            << " start=" << start << " end=" << end;
                }
                valid = false;
                continue;
            }
            if (!timestampReadMin_ || start < timestampReadMin_) timestampReadMin_ = start;
            if (end > timestampReadMax_) timestampReadMax_ = end;
            if (pass.noDispatch) {
                noDispatch.push_back(pass.name);
                continue;
            }
            const double durationMs = static_cast<double>(end - start) * timestampPeriod / 1000000.0;
            if (!positiveFinite(durationMs)) valid = false;
            times[pass.name] += durationMs;
        }
        // Different frame slots may run concurrently. A confirmed slot
        // cannot overlap its own previous use, and both global endpoints
        // must advance. Standalone users retain the stricter disjoint check.
        if (currentQueryFrameIndex_ >= standaloneQueryCount)
            timestampPreviousBound_ = std::max(frameData.lastSampleEnd, timestampLastStart_);
        if (valid && !times.empty() && timestampReadMin_ > timestampPreviousBound_ &&
            timestampReadMax_ > timestampLastTickBound_ &&
            frameData.recordingSequence > timestampResolvedSequence_) {
            if (timestampReadMin_ <= timestampLastTickBound_ && std::getenv("RG_PROF")) {
                static std::atomic<bool> reported{false};
                if (!reported.exchange(true)) {
                    PRIMAL_LOG_STREAM(Info, "Render") << "[RG-Perf] overlapping slots previous_end="
                        << timestampLastTickBound_ << " start=" << timestampReadMin_
                        << " end=" << timestampReadMax_ << " slot_previous_end=" << frameData.lastSampleEnd;
                }
            }
            if (frameData.encoders.first) ReportEncoderTimestamps(frameData, results.data());
            frameData.lastSampleEnd = timestampReadMax_;
            timestampLastStart_ = timestampReadMin_;
            passExecutionTimes_ = std::move(times);
            noDispatchPasses_ = std::move(noDispatch);
            timestampResolvedSequence_ = frameData.recordingSequence;
            timestampLastTickBound_ = timestampReadMax_;
            timestampResultsFresh_ = true;
        }
    }
}

void RenderGraph::ReportEncoderTimestamps(FrameQueryData& frame, const u64* markers) {
    auto& trace = frame.encoders;
    utl::vector<u64> samples(trace.next - trace.first);
    bool valid = trace.complete && !samples.empty() &&
        device_.GetQueryPoolResults(frame.queryPool, trace.first, static_cast<u32>(samples.size()),
                                    samples.data(), sizeof(u64));
    const auto tick = [&](u32 i) { return i < trace.first ? markers[i] : samples[i - trace.first]; };
    // Recycled Metal counter buffers may still contain positive samples.
    // Bound against this slot only. Other submitted slots can overlap.
    const u64 previous = std::max(frame.lastSampleEnd, trace.lastEnd);
    std::ostringstream out;
    out << "[RG_ENCODERS] {\"sequence\":" << frame.recordingSequence
        << ",\"frame\":" << trace.frame << ",\"graph\":" << trace.graph << ",\"epoch\":" << trace.epoch
        << ",\"slot\":" << currentQueryFrameIndex_ - standaloneQueryCount
        << ",\"serial\":" << frame.slotSerial << ",\"ranges\":[";
    const char* separator = "";
    for (const auto& range : trace.ranges) {
        if (!valid) break;
        const u64 start = tick(range.start), end = tick(range.end);
        valid = start > previous && start < end;
        if (valid) trace.lastEnd = std::max(trace.lastEnd, end);
        out << separator << '[' << range.pass << ',' << std::quoted(frame.passes[range.pass].name)
            << ',' << range.encoder << ',' << std::quoted(range.stage) << ',' << start << ',' << end << ']';
        separator = ",";
    }
    out << "],\"valid\":" << valid << '}';
    prism::diag::Emit(prism::diag::kLevelInfo, "Render", out.str().c_str());
}

} // namespace prism::graphics::rendergraph

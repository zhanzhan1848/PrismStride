// Windows-only: requires ENABLE_D3D12 (_WIN32)
//
// D3D12DescriptorHeaps.cpp — 描述符堆管理实现（M1 F1-5）。
#include "D3D12DescriptorHeaps.h"

#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

#include <algorithm>
#include <cassert>
#include <cstdlib>  // R21-C：FrameTraceEnabled 的 std::getenv
#include <string>   // R22-S1：LogSamplerSharingStats 的逐槽高水位拼接

#include "D3D12Abi.h"
#include "D3D12StateMapping.h"
#include "D3D12Fence.h"

#include "D3D12Device.h"

#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::rhi::d3d12 {

// ============================================================================
// SlotPool：持久槽位 free-list
// ============================================================================

void D3D12DescriptorHeapManager::SlotPool::Init(u32 capacity) {
    next_ = 0;
    capacity_ = capacity;
    free_.clear();
    free_.reserve(capacity);
}

u32 D3D12DescriptorHeapManager::SlotPool::Alloc() {
    if (!free_.empty()) {
        const u32 slot = free_.back();
        free_.pop_back();
        return slot;
    }
    if (next_ < capacity_) {
        const u32 slot = next_++;
        const u32 live = next_ - static_cast<u32>(free_.size());
        if (live > highWater_) highWater_ = live;
        return slot;
    }
    // R34：静默耗尽改留痕——调用方（纹理 SRV/UAV/RTV/DSV 槽）此前拿到
    // kInvalidSlot 后各自静默失败（纹理 INVALID/视图死槽），黑帧排查无据。
    PRIMAL_LOG_STREAM(Error, "RHI")
        << "[D3D12DescriptorHeaps] persistent slot pool exhausted (capacity="
        << capacity_ << " highWater=" << highWater_ << ")" << std::endl;
    return kInvalidSlot;
}

void D3D12DescriptorHeapManager::SlotPool::Free(u32 slot) {
    if (slot != kInvalidSlot && slot < capacity_) {
        // R57：double-free 探测——槽复用冲突（两活纹理同 RTV/UAV 槽）会把
        // 先创建者的描述符覆盖掉（clear/draw 全写到别人资源上，本体恒零——
        // deferred_out 恒零的新统一嫌疑，与 R42 主堆 SlotPool 同族）。
        if (std::find(free_.begin(), free_.end(), slot) != free_.end()) {
            PRIMAL_LOG_STREAM(Error, "RHI")
                << "[D3D12_SLOTPOOL] DOUBLE FREE: pool='" << (name_ ? name_ : "?")
                << "' slot=" << slot << " (两活对象共享同一描述符槽→描述符被"
                   "覆盖→写零族)" << std::endl;
            return;  // 拒绝二次入队
        }
        free_.push_back(slot);
    }
}

// ============================================================================
// 初始化 / 关闭
// ============================================================================

namespace {

bool CreateTypedHeap(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type,
                     u32 capacity, bool shaderVisible,
                     Microsoft::WRL::ComPtr<ID3D12DescriptorHeap>& out) {
    D3D12_DESCRIPTOR_HEAP_DESC desc{};
    desc.Type = type;
    desc.NumDescriptors = capacity;
    // shader-visible 标志：CBV/SRV/UAV 主堆与 Sampler 堆需要；RTV/DSV 不允许。
    desc.Flags = shaderVisible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
                               : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    desc.NodeMask = 0;
    return SUCCEEDED(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&out)));
}

} // namespace

bool D3D12DescriptorHeapManager::Initialize(ID3D12Device* device, const Config& config) {
    if (!device || config.frameSlotCount == 0) return false;

    if (!CreateTypedHeap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                         config.cbvSrvUavCapacity, true, cbvSrvUavHeap_)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12DescriptorHeaps] CBV/SRV/UAV heap creation failed" << std::endl;
        return false;
    }
    if (!CreateTypedHeap(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                         config.samplerCapacity, true, samplerHeap_)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12DescriptorHeaps] sampler heap creation failed" << std::endl;
        return false;
    }
    if (!CreateTypedHeap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                         config.rtvCapacity, false, rtvHeap_)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12DescriptorHeaps] RTV heap creation failed" << std::endl;
        return false;
    }
    if (!CreateTypedHeap(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                         config.dsvCapacity, false, dsvHeap_)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12DescriptorHeaps] DSV heap creation failed" << std::endl;
        return false;
    }
    // shadow 堆（R13/T1 双写模型，语义见头文件）：与 visible 堆同容量、
    // 非 shader-visible。失败=fatal（后续所有 Create*View 双写与 CopyDescriptors
    // 源读都依赖它们，缺省必然回到 #654 非法读）。
    if (!CreateTypedHeap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                         config.cbvSrvUavCapacity, false, cbvSrvUavShadowHeap_)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12DescriptorHeaps] CBV/SRV/UAV shadow heap creation failed" << std::endl;
        return false;
    }
    if (!CreateTypedHeap(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                         config.samplerCapacity, false, samplerShadowHeap_)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12DescriptorHeaps] sampler shadow heap creation failed" << std::endl;
        return false;
    }

    device_ = device;
    // R19-4：容量镜像（写入点断言上界；与 shadow/visible 两堆同值——两堆
    // 创建时均用同一 config 字段，见上方 CreateTypedHeap 调用）。
    cbvSrvUavCapacity_ = config.cbvSrvUavCapacity;
    samplerCapacity_ = config.samplerCapacity;
    cbvSrvUavDescriptorSize_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    samplerDescriptorSize_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    rtvDescriptorSize_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    dsvDescriptorSize_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);

    cbvSrvUavCpuStart_ = cbvSrvUavHeap_->GetCPUDescriptorHandleForHeapStart();
    cbvSrvUavGpuStart_ = cbvSrvUavHeap_->GetGPUDescriptorHandleForHeapStart();
    samplerCpuStart_ = samplerHeap_->GetCPUDescriptorHandleForHeapStart();
    samplerGpuStart_ = samplerHeap_->GetGPUDescriptorHandleForHeapStart();
    cbvSrvUavShadowCpuStart_ = cbvSrvUavShadowHeap_->GetCPUDescriptorHandleForHeapStart();
    samplerShadowCpuStart_ = samplerShadowHeap_->GetCPUDescriptorHandleForHeapStart();
    rtvCpuStart_ = rtvHeap_->GetCPUDescriptorHandleForHeapStart();
    dsvCpuStart_ = dsvHeap_->GetCPUDescriptorHandleForHeapStart();

    frameSlotCount_ = config.frameSlotCount;
    perSlotGuardTarget_.assign(frameSlotCount_, 0);
    // R23 limbo 堆：与 visible/shadow 同容量非可见堆（绝对槽位坐标 1:1）。
    // 失败非 fatal——退化行为 = 同槽旧纪元迁移跳过内容拷贝（写入路径全量
    // 重写的 set 不受影响；见 EnsureSetRegionCurrent R23 注），记 Error 留痕。
    if (!CreateTypedHeap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                         config.cbvSrvUavCapacity, false, cbvSrvUavLimboHeap_)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12DescriptorHeaps] CBV/SRV/UAV limbo heap creation failed"
            << " (same-slot stale migration content will not be preserved)" << std::endl;
        if (stableTables_) return false; // buffer view sources require this heap
    } else {
        cbvSrvUavLimboCpuStart_ = cbvSrvUavLimboHeap_->GetCPUDescriptorHandleForHeapStart();
    }
    if (!CreateTypedHeap(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                         config.samplerCapacity, false, samplerLimboHeap_)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12DescriptorHeaps] sampler limbo heap creation failed"
            << " (same-slot stale sampler migration content will not be preserved)" << std::endl;
    } else {
        samplerLimboCpuStart_ = samplerLimboHeap_->GetCPUDescriptorHandleForHeapStart();
    }
    mainLimboEpoch_.assign(frameSlotCount_, 0);
    samplerLimboEpoch_.assign(frameSlotCount_, 0);
    mainLimboValid_.assign(frameSlotCount_, 0);    // R42：valid 标志取代 epoch==0 哨兵
    samplerLimboValid_.assign(frameSlotCount_, 0);
    // CBV/SRV/UAV 主堆布局：前段持久（纹理 SRV/UAV 拷贝源），后段帧槽线性
    // （set 实例表）。
    if (config.cbvSrvUavPersistentCapacity >= config.cbvSrvUavCapacity) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12DescriptorHeaps] cbvSrvUavPersistentCapacity >= capacity" << std::endl;
        return false;
    }
    cbvSrvUavLinearBase_ = config.cbvSrvUavPersistentCapacity;
    currentSlot_ = 0;
    mainLinear_.Init(cbvSrvUavLinearBase_,
                     (config.cbvSrvUavCapacity - cbvSrvUavLinearBase_) / frameSlotCount_,
                     frameSlotCount_);

    // sampler 堆布局：前段持久 SlotPool（SamplerHandle 对象），后段帧槽线性
    // （set 实例的 sampler 表——descriptor table 需要连续槽位）。
    if (config.samplerPersistentCapacity >= config.samplerCapacity) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12DescriptorHeaps] samplerPersistentCapacity >= samplerCapacity" << std::endl;
        return false;
    }
    samplerPersistentCapacity_ = config.samplerPersistentCapacity;
    samplerLinearBase_ = config.samplerPersistentCapacity;
    samplerLinear_.Init(samplerLinearBase_,
                        (config.samplerCapacity - samplerLinearBase_) / frameSlotCount_,
                        frameSlotCount_);
    // R22-S1：sampler 表内容级共享记账（策略见 D3D12DescriptorSlotPolicy.h）。
    samplerSharing_.Init(kSamplerSharingMaxEntries);

    if (stableTables_) {
        bufferViewSources_.Init(config.cbvSrvUavCapacity);
        bufferViewSources_.SetName("setBufferViews");
    }
    cbvSrvUavPersistentSlots_.Init(config.cbvSrvUavPersistentCapacity);
    rtvSlots_.Init(config.rtvCapacity);
    dsvSlots_.Init(config.dsvCapacity);
    samplerSlots_.Init(config.samplerPersistentCapacity);
    // R57：double-free 探测的池名
    cbvSrvUavPersistentSlots_.SetName("cbvSrvUavPersistent");
    rtvSlots_.SetName("rtv");
    dsvSlots_.SetName("dsv");
    samplerSlots_.SetName("samplerPersistent");
    // R64：堆代数自增——纹理创建期（[D3D12_VA]）与 pass 执行期
    //（[D3D12_RTVAUDIT]）各打一次，代数漂移 = 槽号跨堆重建陈旧。
    ++heapGeneration_;
    // R18-B：容量随初始化落日志——十七测"31+2>32"式耗尽在 Windows 侧
    // 可直接对账（采样器堆 2048 规范上限满配，见头文件容量规划注）。
    PRIMAL_LOG_STREAM(Info, "RHI")
        << "[D3D12DescriptorHeaps] heaps ready: cbvSrvUav=" << config.cbvSrvUavCapacity
        << " (persistent " << config.cbvSrvUavPersistentCapacity
        << ", per-slot " << mainLinear_.SlotCapacity() << ")"
        << ", stableTables=" << (stableTables_ ? 1 : 0)
        << ", sampler=" << config.samplerCapacity
        << " (persistent " << config.samplerPersistentCapacity
        << ", per-slot " << samplerLinear_.SlotCapacity() << ")"
        << ", rtv=" << config.rtvCapacity << ", dsv=" << config.dsvCapacity
        << ", gen=" << heapGeneration_ << std::endl;
    return true;
}

void D3D12DescriptorHeapManager::Shutdown() {
    // R22-S1：关机统计（对无 BeginFrame 的宿主——M 系列测试 harness 的
    // 实测形态，帧槽静止、bump 单调——本行是唯一的全周期高水位总账）。
    if (device_) LogSamplerSharingStats("shutdown");
    device_ = nullptr;
    cbvSrvUavHeap_.Reset();
    samplerHeap_.Reset();
    rtvHeap_.Reset();
    dsvHeap_.Reset();
    cbvSrvUavShadowHeap_.Reset();
    samplerShadowHeap_.Reset();
    cbvSrvUavLimboHeap_.Reset();   // R23
    samplerLimboHeap_.Reset();     // R23
    perSlotGuardTarget_.clear();
    mainLimboEpoch_.clear();       // R23
    samplerLimboEpoch_.clear();    // R23
    mainLimboValid_.clear();       // R42
    samplerLimboValid_.clear();    // R42
}

// ============================================================================
// 帧槽线性分配（fence 完成值复用判定——F0-11 契约 §3.4；bump/epoch 数学在
// DescriptorFrameSlotPolicy，R21-C）
// ============================================================================

namespace {
/// R21-C 帧级埋点开关（默认关；PRIMAL_D3D12_FRAME_TRACE=1 开——逐帧输出
/// 堆 high-water/纪元/护拦，黑帧帧号与堆事件对齐用，日志走 stderr）。
bool FrameTraceEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("PRIMAL_D3D12_FRAME_TRACE");
        return v && v[0] == '1';
    }();
    return enabled;
}
} // namespace

void D3D12DescriptorHeapManager::AdvanceAfterWait(u32 frameSlot, const D3D12FencePool& fence) {
    currentSlot_ = mainLinear_.SlotIndexOf(frameSlot);
    // R34：堆水位周期遥测（每 60 BeginFrame 一行）——rotation 惰性（harness
    // 宿主形态）下线性 bump 单调涨，sharing stats 仅在新 sampler 内容时打、
    // 会漏掉撞顶时刻；SPGI/blit 死写与线性/持久容量临界的判别面。
    {
        static u32 s_telemetryCount = 0;
        if (++s_telemetryCount % 60u == 1u) {
            PRIMAL_LOG_STREAM(Info, "RHI")
                << "[D3D12DescHeaps] telemetry bf#" << s_telemetryCount
                << " slot=" << currentSlot_
                << " mainBump=" << mainLinear_.Bump()
                << "/" << mainLinear_.SlotCapacity()
                << " mainHW0=" << mainLinear_.HighWaterFor(0)
                << " persistentHW=" << cbvSrvUavPersistentSlots_.HighWater()
                << "/" << cbvSrvUavPersistentSlots_.Capacity() << std::endl;
        }
    }
    // R21-C：策略类推进（bump 归零 + 槽纪元自增——旧纪元的 set 区段全部
    // 作废，RegionIsCurrent 按 (slot, epoch) 双键判定，见策略头注）。
    mainLinear_.BeginFrame(frameSlot);
    samplerLinear_.BeginFrame(frameSlot);
    // R23 limbo 快照：把刚回收槽上一轮的线性区内容（shadow 副本）在任何新
    // 分配覆写之前整段拷入 limbo 堆。此后同槽旧纪元 set 的迁移（cbIdx 三缓
    // 冲 set 每第 3 帧回归）从 limbo 取源——既消除 debug-layer #653 的区间
    // 重叠 UB，也消除"源区段已被本帧更早分配覆写→静默拷入垃圾"的通路。
    // 快照纪元 = 刚结束那一轮的纪元（SlotEpoch 已自增，-1 即上一轮）。
    // 开销：每 3 帧一次 lastCycleHigh 个描述符的 CPU 拷贝（CI 实测高水位
    // ~2868/槽 ≈ 90KB，可忽略）。
    // R42（2026-11-21）三修：
    //  ① 去 SlotEpoch>=2 门——首周期同样可能有上一轮内容（init 期分配全部
    //    落在 slot 0 的 epoch 0，首个 slot-0 BeginFrame 跳过即丢，19 个
    //    init 期 set 首触迁移 beyond-limbo 丢内容 = R41b 实证）；空轮由
    //    n>0 判定自然跳过（LastCycleHighFor 已随策略 R42 修复为本槽
    //    上一轮真实终值——旧实现被上一槽的消耗跨槽污染，快照长度错误，
    //    截断后高位 set 从 limbo 拷到旧纪元陈旧描述符 = FwdVelocity 错位
    //    机制闭环）。
    //  ② valid 标志取代 epoch==0 哨兵——prevEpoch=0 是合法首周期纪元。
    if (device_ && !stableTables_) {
        const u64 prevEpoch = mainLinear_.SlotEpoch(currentSlot_) - 1;
        const u32 n = mainLinear_.LastCycleHighFor(currentSlot_);
        if (n > 0 && cbvSrvUavLimboHeap_) {
            D3D12_CPU_DESCRIPTOR_HANDLE dst = cbvSrvUavLimboCpuStart_;
            dst.ptr += static_cast<SIZE_T>(mainLinear_.SlotBaseFor(currentSlot_))
                       * cbvSrvUavDescriptorSize_;
            D3D12_CPU_DESCRIPTOR_HANDLE src = cbvSrvUavShadowCpuStart_;
            src.ptr += static_cast<SIZE_T>(mainLinear_.SlotBaseFor(currentSlot_))
                       * cbvSrvUavDescriptorSize_;
            device_->CopyDescriptorsSimple(n, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            mainLimboEpoch_[currentSlot_] = prevEpoch;
            mainLimboValid_[currentSlot_] = 1;
        } else {
            mainLimboValid_[currentSlot_] = 0;
        }
        const u32 sn = samplerLinear_.LastCycleHighFor(currentSlot_);
        if (sn > 0 && samplerLimboHeap_) {
            D3D12_CPU_DESCRIPTOR_HANDLE dst = samplerLimboCpuStart_;
            dst.ptr += static_cast<SIZE_T>(samplerLinear_.SlotBaseFor(currentSlot_))
                       * samplerDescriptorSize_;
            D3D12_CPU_DESCRIPTOR_HANDLE src = samplerShadowCpuStart_;
            src.ptr += static_cast<SIZE_T>(samplerLinear_.SlotBaseFor(currentSlot_))
                       * samplerDescriptorSize_;
            device_->CopyDescriptorsSimple(sn, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
            samplerLimboEpoch_[currentSlot_] = prevEpoch;
            samplerLimboValid_[currentSlot_] = 1;
        } else {
            samplerLimboValid_[currentSlot_] = 0;
        }
    }
    if (FrameTraceEnabled()) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12FrameTrace] BeginFrame: slot=" << currentSlot_
            << " epoch=" << mainLinear_.SlotEpoch(currentSlot_)
            << " mainLastCycle=" << mainLinear_.LastCycleHighFor(currentSlot_)
            << "/" << mainLinear_.SlotCapacity()
            << " mainAllTimeHW=" << mainLinear_.HighWaterFor(currentSlot_)
            << " samplerLastCycle=" << samplerLinear_.LastCycleHighFor(currentSlot_)
            << "/" << samplerLinear_.SlotCapacity()
            << " guard=" << perSlotGuardTarget_[currentSlot_]
            << " fenceCompleted=" << fence.GetCompletedValue() << std::endl;
    }
}

bool D3D12DescriptorHeapManager::AllocShaderVisible(u32 count, u32& outBaseSlot) {
    if (!mainLinear_.Alloc(count, outBaseSlot)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12DescriptorHeaps] frame slot " << currentSlot_
            << " descriptor capacity exhausted (bump=" << mainLinear_.Bump()
            << " need=" << count << " capacity=" << mainLinear_.SlotCapacity()
            << ")" << std::endl;
        return false;  // 显式失败，不静默回绕
    }
    return true;
}

u32 D3D12DescriptorHeapManager::AllocCbvSrvUavPersistent() {
    return cbvSrvUavPersistentSlots_.Alloc();
}

void D3D12DescriptorHeapManager::FreeCbvSrvUavPersistent(u32 slot) {
    cbvSrvUavPersistentSlots_.Free(slot);
}

// ============================================================================
// 句柄换算
// ============================================================================

D3D12_CPU_DESCRIPTOR_HANDLE D3D12DescriptorHeapManager::CbvSrvUavCpuHandle(u32 slot) const {
    D3D12_CPU_DESCRIPTOR_HANDLE h = cbvSrvUavCpuStart_;
    h.ptr += static_cast<SIZE_T>(slot) * cbvSrvUavDescriptorSize_;
    return h;
}

D3D12_GPU_DESCRIPTOR_HANDLE D3D12DescriptorHeapManager::CbvSrvUavGpuHandle(u32 slot) const {
    D3D12_GPU_DESCRIPTOR_HANDLE h = cbvSrvUavGpuStart_;
    h.ptr += static_cast<UINT64>(slot) * cbvSrvUavDescriptorSize_;
    return h;
}

// ============================================================================
// shadow 堆句柄换算 + 双写拷贝（R13/T1；语义见头文件双堆模型）
// R19-4 断言布防：所有 shadow 写入/拷贝入口 assert 槽位+数量不越容量——
// 十八测 M3/M4/M6 的 D3D12SDKLayers.dll 内部 0xC0000005 若源于越界描述符
// 写入（R18-B 容量变更冲突假说族的残余），Debug 断言先崩在我们这一行，
// 崩溃栈可直接定位（Windows Debug 配置；Release 的 NDEBUG 静默移除）。
// ============================================================================

D3D12_CPU_DESCRIPTOR_HANDLE D3D12DescriptorHeapManager::CbvSrvUavShadowCpuHandle(u32 slot) const {
    assert(slot < cbvSrvUavCapacity_);
    D3D12_CPU_DESCRIPTOR_HANDLE h = cbvSrvUavShadowCpuStart_;
    h.ptr += static_cast<SIZE_T>(slot) * cbvSrvUavDescriptorSize_;
    return h;
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12DescriptorHeapManager::SamplerShadowCpuHandle(u32 slot) const {
    assert(slot < samplerCapacity_);
    D3D12_CPU_DESCRIPTOR_HANDLE h = samplerShadowCpuStart_;
    h.ptr += static_cast<SIZE_T>(slot) * samplerDescriptorSize_;
    return h;
}

void D3D12DescriptorHeapManager::CopyCbvSrvUavShadowToVisible(u32 slot, u32 count) {
    if (!device_ || count == 0) return;
    assert(slot < cbvSrvUavCapacity_);
    assert(count <= cbvSrvUavCapacity_ - slot);
    D3D12_CPU_DESCRIPTOR_HANDLE src = cbvSrvUavShadowCpuStart_;
    src.ptr += static_cast<SIZE_T>(slot) * cbvSrvUavDescriptorSize_;
    // 目的=visible 堆同槽位（write-only 合法方向）；源=shadow（可读）。
    D3D12_CPU_DESCRIPTOR_HANDLE dst = cbvSrvUavCpuStart_;
    dst.ptr += static_cast<SIZE_T>(slot) * cbvSrvUavDescriptorSize_;
    device_->CopyDescriptorsSimple(count, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

void D3D12DescriptorHeapManager::CopySamplerShadowToVisible(u32 slot, u32 count) {
    if (!device_ || count == 0) return;
    assert(slot < samplerCapacity_);
    assert(count <= samplerCapacity_ - slot);
    D3D12_CPU_DESCRIPTOR_HANDLE src = samplerShadowCpuStart_;
    src.ptr += static_cast<SIZE_T>(slot) * samplerDescriptorSize_;
    D3D12_CPU_DESCRIPTOR_HANDLE dst = samplerCpuStart_;
    dst.ptr += static_cast<SIZE_T>(slot) * samplerDescriptorSize_;
    device_->CopyDescriptorsSimple(count, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
}

u32 D3D12DescriptorHeapManager::AllocRtv() { return rtvSlots_.Alloc(); }
void D3D12DescriptorHeapManager::FreeRtv(u32 slot) { rtvSlots_.Free(slot); }
D3D12_CPU_DESCRIPTOR_HANDLE D3D12DescriptorHeapManager::RtvCpuHandle(u32 slot) const {
    D3D12_CPU_DESCRIPTOR_HANDLE h = rtvCpuStart_;
    h.ptr += static_cast<SIZE_T>(slot) * rtvDescriptorSize_;
    return h;
}

u32 D3D12DescriptorHeapManager::AllocDsv() { return dsvSlots_.Alloc(); }
void D3D12DescriptorHeapManager::FreeDsv(u32 slot) { dsvSlots_.Free(slot); }
D3D12_CPU_DESCRIPTOR_HANDLE D3D12DescriptorHeapManager::DsvCpuHandle(u32 slot) const {
    D3D12_CPU_DESCRIPTOR_HANDLE h = dsvCpuStart_;
    h.ptr += static_cast<SIZE_T>(slot) * dsvDescriptorSize_;
    return h;
}

u32 D3D12DescriptorHeapManager::AllocSampler() { return samplerSlots_.Alloc(); }
void D3D12DescriptorHeapManager::FreeSampler(u32 slot) {
    // R22-S1：先 purge 引用该持久槽的共享条目——槽位回收进 free-list 后可被
    // 新 sampler 复用；处方若仍指向它，后续按处方重建会拷到别人的描述符
    // （引用已销毁 sampler 的 set 属 Vulkan 同款 UB：spec 禁止销毁仍被
    // descriptor set 引用的 sampler——purge 让"UB"停留在不可解析，而不是
    // 静默拷错内容）。
    if (slot != kInvalidSlot) PurgeSamplerSharingForPersistentSlot(slot);
    samplerSlots_.Free(slot);
}
D3D12_CPU_DESCRIPTOR_HANDLE D3D12DescriptorHeapManager::SamplerCpuHandle(u32 slot) const {
    D3D12_CPU_DESCRIPTOR_HANDLE h = samplerCpuStart_;
    h.ptr += static_cast<SIZE_T>(slot) * samplerDescriptorSize_;
    return h;
}

D3D12_GPU_DESCRIPTOR_HANDLE D3D12DescriptorHeapManager::SamplerGpuHandle(u32 slot) const {
    D3D12_GPU_DESCRIPTOR_HANDLE h = samplerGpuStart_;
    h.ptr += static_cast<UINT64>(slot) * samplerDescriptorSize_;
    return h;
}

bool D3D12DescriptorHeapManager::AllocSamplerRange(u32 count, u32& outBaseSlot) {
    if (!samplerLinear_.Alloc(count, outBaseSlot)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12DescriptorHeaps] frame slot " << currentSlot_
            << " sampler range capacity exhausted (bump=" << samplerLinear_.Bump()
            << " need=" << count << " capacity=" << samplerLinear_.SlotCapacity()
            << ")" << std::endl;
        return false;
    }
    return true;
}

bool D3D12DescriptorHeapManager::MaterializeSamplerRange(const u32* srcSlots,
                                                         u32 count,
                                                         u32& outBaseSlot) {
    // R22-S1：内容处方的"每内容每槽一次"物化（语义见策略类注）。分配失败
    // 的日志沿用 AllocSamplerRange 的耗尽签名（补 unique 上下文）。
    if (!srcSlots || count == 0) return false;
    if (!samplerLinear_.Alloc(count, outBaseSlot)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12DescriptorHeaps] frame slot " << currentSlot_
            << " sampler range capacity exhausted (bump=" << samplerLinear_.Bump()
            << " need=" << count << " capacity=" << samplerLinear_.SlotCapacity()
            << "; unique sampler contents exceed per-slot capacity)" << std::endl;
        return false;
    }
    assert(outBaseSlot < samplerCapacity_);
    assert(count <= samplerCapacity_ - outBaseSlot);
    // 内容物化：逐项双写（R13/T1）——源读 sampler 持久槽的 shadow 副本，先
    // 落区间 shadow 再镜像 visible 同槽。只处理已写项：未写项的 shadow/
    // visible 均保持区间原样（未定义描述符——与"未写入绑定的采样器未定义"
    // 语义一致），且不把未初始化的 shadow 槽当拷贝源（与原逐项写入路径
    // 相同的 debug-layer 暴露面：原路径也只对已写项做 shadow→visible）。
    for (u32 i = 0; i < count; ++i) {
        if (srcSlots[i] == SamplerTableSharingPolicy::kUnwritten) continue;
        assert(srcSlots[i] < samplerPersistentCapacity_);
        device_->CopyDescriptorsSimple(
            1, SamplerShadowCpuHandle(outBaseSlot + i),
            SamplerShadowCpuHandle(srcSlots[i]),
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
        CopySamplerShadowToVisible(outBaseSlot + i);
    }
    return true;
}

void D3D12DescriptorHeapManager::LogSamplerSharingStats(const char* when) {
    // R22-S1 init 诊断（任务要求保留并补充）：唯一 sampler 内容数、当前槽
    // 活跃共享区间数、每槽 sampler 线性区高水位、主堆每槽高水位——耗尽
    // 类问题的第一手对账数据。逐槽高水位按 frameSlotCount_ 展开。
    std::string samplerHighWater, mainHighWater;
    for (u32 s = 0; s < frameSlotCount_; ++s) {
        if (s != 0) { samplerHighWater += ", "; mainHighWater += ", "; }
        samplerHighWater += std::to_string(samplerLinear_.HighWaterFor(s));
        mainHighWater += std::to_string(mainLinear_.HighWaterFor(s));
    }
    PRIMAL_LOG_STREAM(Info, "RHI")
        << "[D3D12DescriptorHeaps] sampler sharing stats ("
        << (when ? when : "?") << "): uniqueSamplerContents="
        << samplerSharing_.UniqueKeyCount()
        << " activeSharedRanges(slot " << currentSlot_ << ")="
        << samplerSharing_.ActiveEntryCount(currentSlot_,
                                            samplerLinear_.SlotEpoch(currentSlot_))
        << " samplerHighWaterPerSlot=[" << samplerHighWater << "]/"
        << samplerLinear_.SlotCapacity()
        << " mainHighWaterPerSlot=[" << mainHighWater << "]/"
        << mainLinear_.SlotCapacity() << std::endl;
}

// ============================================================================
// D3D12DescriptorSetLayout — 绑定分类与区段排列（契约见 D3D12Pipeline.h）
// ============================================================================

namespace {

/// DescriptorType → (主段类, 进 sampler 段)。
/// CombinedImageSampler：图像进 SRV 段 + 采样器进 sampler 段（D3D12 分离）。
void ClassifyBinding(const DescriptorSetLayoutBinding& b,
                     D3D12_DESCRIPTOR_RANGE_TYPE& outMain, bool& outHasMain,
                     bool& outHasSampler) {
    ClassifyDescriptorBinding(b, outMain, outHasMain, outHasSampler);
}

} // namespace

// R12-B：原匿名命名空间实现本体（语义不变，含 R11-A 规则），提升为 d3d12
// 命名空间可链接符号供 D3D12Pipeline::BuildRootSignature 按"每条原始声明
// 各自分类"收集 range（重复 binding 号的不同类型声明不再经 QueryBinding
// 首匹配折算成同类——ShadowFilter 布局 b0 双声明的重叠拒绝根修）。
void ClassifyDescriptorBinding(const DescriptorSetLayoutBinding& b,
                               D3D12_DESCRIPTOR_RANGE_TYPE& outMain, bool& outHasMain,
                               bool& outHasSampler) {
    outHasMain = false;
    outHasSampler = false;
    switch (b.descriptorType) {
        case DescriptorType::UniformBuffer:
        case DescriptorType::UniformBufferDynamic:
            outMain = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
            outHasMain = true;
            return;
        case DescriptorType::SampledImage:
        case DescriptorType::SampledDepthImage:
        case DescriptorType::InputAttachment:
        case DescriptorType::UniformTexelBuffer:
            outMain = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
            outHasMain = true;
            return;
        case DescriptorType::CombinedImageSampler:
            outMain = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
            outHasMain = true;
            outHasSampler = true;
            return;
        case DescriptorType::Sampler:
            outHasSampler = true;
            outMain = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;  // 未用（hasMain=false）
            return;
        case DescriptorType::StorageImage:
        case DescriptorType::StorageTexelBuffer:
        case DescriptorType::Unknown:
        default:
            // 写类 → UAV；readonly → SRV。
            outMain = b.readonly ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                                 : D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
            outHasMain = true;
            return;
        case DescriptorType::StorageBuffer: {
            // Legacy graphics layouts omit readonly for ByteAddressBuffer (tN).
            // A graphics RWByteAddressBuffer (uN), e.g. VT feedback, opts in.
            const u32 computeBit = static_cast<u32>(ShaderStage::Compute);
            const bool graphicsOnly =
                (static_cast<u32>(b.stageFlags) & computeBit) == 0;
            const bool writable = (b.flags & DescriptorBindingFlags::WritableStorage)
                                    != DescriptorBindingFlags::None;
            outMain = ((graphicsOnly && !writable) || b.readonly)
                          ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                          : D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
            outHasMain = true;
            return;
        }
    }
}

D3D12DescriptorSetLayout::D3D12DescriptorSetLayout(RHIDeviceBase& device,
                                                   const DescriptorSetLayoutDesc& desc)
    : RHIDescriptorSetLayout(device, desc) {}

bool D3D12DescriptorSetLayout::Initialize() {
    // 段排列：主段（CBV 类 binding 升序 → SRV 类 → UAV 类）→ sampler 段
    // （Sampler/Combined binding 升序）。偏移在段内累计。
    struct Item {
        DescriptorType declared;
        u32 binding;
        u32 count;
        D3D12_DESCRIPTOR_RANGE_TYPE mainType;
        bool hasMain;
        bool hasSampler;
    };
    utl::vector<Item> items;
    for (const auto& b : bindings_) {
        D3D12_DESCRIPTOR_RANGE_TYPE mainType;
        bool hasMain, hasSampler;
        ClassifyBinding(b, mainType, hasMain, hasSampler);
        if (!hasMain && !hasSampler) continue;  // Unknown 类跳过（防御）
        items.push_back({b.descriptorType, b.binding, b.descriptorCount ? b.descriptorCount : 1,
                         mainType, hasMain, hasSampler});
    }
    // 主段排序：类优先级（CBV<SRV<UAV）→ binding 升序。
    const auto typeRank = [](D3D12_DESCRIPTOR_RANGE_TYPE t) {
        return t == D3D12_DESCRIPTOR_RANGE_TYPE_CBV ? 0
             : t == D3D12_DESCRIPTOR_RANGE_TYPE_SRV ? 1 : 2;
    };
    std::sort(items.begin(), items.end(), [&](const Item& a, const Item& b) {
        const u32 mainA = a.hasMain ? typeRank(a.mainType) : 3;
        const u32 mainB = b.hasMain ? typeRank(b.mainType) : 3;
        if (mainA != mainB) return mainA < mainB;
        return a.binding < b.binding;
    });

    u32 mainCursor = 0, samplerCursor = 0;
    slotTable_.clear();
    for (const Item& item : items) {
        BindingClass info;
        info.declared = item.declared;
        info.count = item.count;
        if (item.hasMain) {
            info.hasMain = true;
            info.mainType = item.mainType;
            info.mainOffset = mainCursor;
            mainCursor += item.count;
        }
        if (item.hasSampler) {
            info.hasSampler = true;
            info.samplerOffset = samplerCursor;
            samplerCursor += item.count;
        }
        slotTable_.push_back({item.binding, info});
    }
    // slotTable_ 按 (binding, 类序) 排序——R12-B：宿主 DSL 允许同 binding 号
    // 不同类型的多条声明（ShadowMapModule::InitializeShadowFilter 的
    // binding 0 = UBO + SampledImage 双行，非 Vulkan 平台补 Metal
    // texture(0) 行）。原注释"重复 binding 不存在"不成立；std::sort 对等键
    // 顺序不定，首匹配查询会不确定地在 CBV/SRV 行间摇摆。本排序把同
    // binding 行按类序（CBV<SRV<UAV<sampler-only）确定排列：QueryBinding
    // 首匹配恒取 CBV 行（UBO 写入的正确语义），精确消费方走
    // QueryBindingTyped/QueryBindingWithSampler。
    const auto rowRank = [](const BindingClass& c) {
        if (!c.hasMain) return 3;
        return c.mainType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV ? 0
             : c.mainType == D3D12_DESCRIPTOR_RANGE_TYPE_SRV ? 1 : 2;
    };
    std::sort(slotTable_.begin(), slotTable_.end(),
              [&](const std::pair<u32, BindingClass>& a,
                  const std::pair<u32, BindingClass>& b) {
                  if (a.first != b.first) return a.first < b.first;
                  return rowRank(a.second) < rowRank(b.second);
              });

    // ---- R14（2026-11-16，compute 根签名 t/u 覆盖根修）：合成孪生行 ----
    // 镜像链（GLSL→glslang→spirv-cross→dxc，build_d3d12_shaders.py）的寄存器
    // 字母由 GLSL 源限定符决定，与宿主布局声明无关（dxc -dumpbin 逐件核对，
    // /tmp/r14_work/all_cso_bindings.json 全 188 件镜像审计）：
    //   readonly buffer          → ByteAddressBuffer/StructuredBuffer t{N}
    //   读写/writeonly buffer    → RWByteAddressBuffer             u{N}
    //   image2D（含 readonly）   → RWTexture2D                     u{N}
    //   texture2D（采样）        → Texture2D                       t{N}
    //   UBO → cb{N}、sampler → s{N}（无歧义）。
    // Vulkan 的 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 不区分访问方向，宿主布局
    // 的 descriptorType/readonly 因此与 GLSL 源错位（r13 Windows run
    // 43824892255 实测两族错配，9 个 compute PSO 批量
    // "Root Signature doesn't match Compute Shader"→E_INVALIDARG→device removed）：
    //   A：宿主 StorageBuffer 非 readonly（→u{N}），GLSL 实为 readonly buffer
    //      （shader 要 t{N}）——DDGICardRadianceAvg b2、DDGIProbeIrradiance
    //      FromCards b1-b4/b6、LightCull b3、LightEval b5/b6/b7、IndirectTrace
    //      b7/b12、IndirectResolve b6/b7/b8/b16、CaptureWrite b13；
    //   B：宿主 SampledImage（→t{N}），GLSL 实为 image/写 buffer（shader 要
    //      u{N}）——SurfaceCacheShadow b3/b4、DDGITraceFinalize 族 b14。
    // 修法＝"t/u 孪生覆盖"：对 compute 可见的这两族声明，在对侧字母追加一
    // 行（本表 + 根签名 range + set 写入三处同步），shader 用哪侧都命中；
    // 对侧行是 shader 未用的死槽（合法——根签名允许超额 range，死槽描述符
    // 不被访问即无运行期检查）。顶点/纯像素 stage 不合成（镜像审计 vert
    // CSO 0 个 UAV、材质像素集堆预算紧——b115034 实测 512/slot 打满；残余
    // 错配见任务报告：GBufferVT.frag u6,space1、DeferredLighting.frag s8）。
    // StorageImage 不需要孪生：镜像链对 image（含 readonly）恒产 u{N}，宿主
    // StorageImage 分类恰为 UAV，两侧恒对齐（Dilate b0/b1 实证）。
    // 防御性跳过：同 (binding, 字母) 已有自然行（r12 双声明布局不折不加）、
    // 寄存器区间与任何同字母行重叠（count>1 数组防同可见性重叠——
    // BuildRootSignature 的重叠自检会整布局拒绝，宁缺毋滥）。
    {
        const u32 computeBit = static_cast<u32>(ShaderStage::Compute);
        struct TwinRow { u32 binding; u32 count; D3D12_DESCRIPTOR_RANGE_TYPE type; DescriptorType declared{}; };
        utl::vector<TwinRow> twinRows;
        // 已获孪生的 binding 集（防御性去重——单声明 binding 本不会重复入循环）
        utl::vector<u32> seenTwinBindings;
        // 跳过 0：同 binding 号多条声明（r12 ShadowFilter b0 = UBO +
        // SampledImage 双行）不合成孪生——孪生配对语义只对"单声明 binding"
        // 成立（UBO 写入的补位写入会把 buffer UAV 落进无关孪生槽，破坏
        // R12-B 的按写入声明类型选行原则）。
        utl::vector<u32> multiDeclaredBindings;
        for (const auto& b : bindings_) {
            if (std::find(multiDeclaredBindings.begin(),
                          multiDeclaredBindings.end(), b.binding)
                    != multiDeclaredBindings.end()) continue;
            u32 decls = 0;
            for (const auto& other : bindings_) {
                if (other.binding == b.binding) ++decls;
            }
            if (decls > 1) multiDeclaredBindings.push_back(b.binding);
        }
        for (const auto& b : bindings_) {
            if (std::find(multiDeclaredBindings.begin(),
                          multiDeclaredBindings.end(), b.binding)
                    != multiDeclaredBindings.end()) continue;
            const bool computeVisible =
                (static_cast<u32>(b.stageFlags) & computeBit) != 0;
            // The root ranges and paired writes both query this same slot table.
            // The natural row above remains mandatory for an exact declaration.
            if (!computeVisible || UsesExactComputeView(b)) continue;
            D3D12_DESCRIPTOR_RANGE_TYPE naturalType;
            bool hasMainRow, hasSamplerRow;
            ClassifyBinding(b, naturalType, hasMainRow, hasSamplerRow);
            if (!hasMainRow) continue;
            if (std::find(seenTwinBindings.begin(), seenTwinBindings.end(),
                          b.binding) != seenTwinBindings.end()) continue;
            const u32 count = b.descriptorCount ? b.descriptorCount : 1;
            TwinRow candidate{0, 0, D3D12_DESCRIPTOR_RANGE_TYPE_SRV};
            if (b.descriptorType == DescriptorType::StorageBuffer
                && (naturalType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                    || naturalType == D3D12_DESCRIPTOR_RANGE_TYPE_SRV)) {
                // 族 A/D：StorageBuffer 双向孪生——宿主 readonly 标志在两个
                // 方向上都与 GLSL 源错位（族 A：宿主未置 readonly、GLSL
                // readonly buffer 走 t{N}，DDGIProbeIrradianceFromCards
                // b1-b4/b6 等；族 D：宿主置 readonly、GLSL 实为读写 buffer
                // 走 u{N}，DDGITraceFinalize b14 hit_normal dumpbin 实证
                // "hnb UAV byte r/w u14"）。两向都对侧补行。
                candidate = {b.binding, count,
                             naturalType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                 ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                                 : D3D12_DESCRIPTOR_RANGE_TYPE_UAV};
            } else if ((b.descriptorType == DescriptorType::SampledImage
                        || b.descriptorType == DescriptorType::SampledDepthImage
                        || b.descriptorType == DescriptorType::InputAttachment
                        || b.descriptorType == DescriptorType::UniformTexelBuffer
                        // 族 C：StorageImage+readonly 宿主声明归 SRV，但镜像链
                        // 对 readonly image2D 仍产 RWTexture2D u{N}（cross 的
                        // image 读取走 Load，不折 Texture2D——Shadow b3/b4、
                        // LightCull b0/b1、LightEval b0-2 dumpbin 实证）。
                        || (b.descriptorType == DescriptorType::StorageImage && b.readonly))
                       && naturalType == D3D12_DESCRIPTOR_RANGE_TYPE_SRV) {
                // 族 B/C：自然行 SRV ← 宿主"采样/只读图像"声明；GLSL image/
                // 写 buffer 走 u。
                candidate = {b.binding, count, D3D12_DESCRIPTOR_RANGE_TYPE_UAV};
            } else {
                continue;
            }
            // 跳过 1：同 (binding, 字母) 已有行（r12 双声明或重复声明）。
            bool exists = false;
            for (const auto& [rb, ri] : slotTable_) {
                if (rb == candidate.binding && ri.hasMain
                    && ri.mainType == candidate.type) { exists = true; break; }
            }
            if (exists) continue;
            // 跳过 2：同字母寄存器区间重叠（数组 count>1 与相邻 binding 并存
            // 时孪生会与自然行同可见性重叠——根签名重叠自检整布局拒绝，
            // 不如不合成该孪生保住其余覆盖）。
            bool overlap = false;
            for (const auto& [rb, ri] : slotTable_) {
                if (!ri.hasMain || ri.mainType != candidate.type) continue;
                if (candidate.binding < rb + (ri.count ? ri.count : 1)
                    && rb < candidate.binding + candidate.count) {
                    overlap = true; break;
                }
            }
            if (overlap) continue;
            seenTwinBindings.push_back(b.binding);
            candidate.declared = b.descriptorType;
            twinRows.push_back(candidate);
        }
        // 孪生偏移接在自然行之后（自然行偏移不变——既有消费面零扰动）。
        for (const TwinRow& t : twinRows) {
            BindingClass info;
            info.declared = t.declared;
            info.count = t.count;
            info.hasMain = true;
            info.mainType = t.type;
            info.mainOffset = mainCursor;
            info.twin = true;
            mainCursor += t.count;
            slotTable_.push_back({t.binding, info});
        }
        std::sort(slotTable_.begin(), slotTable_.end(),
                  [&](const std::pair<u32, BindingClass>& a,
                      const std::pair<u32, BindingClass>& b) {
                      if (a.first != b.first) return a.first < b.first;
                      return rowRank(a.second) < rowRank(b.second);
                  });
    }
    totalDescriptors_ = mainCursor;
    samplerCount_ = samplerCursor;
    return true;
}

bool D3D12DescriptorSetLayout::QueryBinding(u32 binding, BindingClass& out) const {
    for (const auto& [b, info] : slotTable_) {
        if (b == binding) {
            out = info;
            return true;
        }
    }
    return false;
}

bool D3D12DescriptorSetLayout::QueryBindingTyped(
    u32 binding, D3D12_DESCRIPTOR_RANGE_TYPE mainType, BindingClass& out) const {
    for (const auto& [b, info] : slotTable_) {
        if (b == binding && info.hasMain && info.mainType == mainType) {
            out = info;
            return true;
        }
    }
    return false;
}

bool D3D12DescriptorSetLayout::QueryBindingWithSampler(u32 binding,
                                                       BindingClass& out) const {
    for (const auto& [b, info] : slotTable_) {
        if (b == binding && info.hasSampler) {
            out = info;
            return true;
        }
    }
    return false;
}

bool D3D12DescriptorSetLayout::QueryBindingTwin(
    u32 binding, D3D12_DESCRIPTOR_RANGE_TYPE naturalType, BindingClass& out) const {
    for (const auto& [b, info] : slotTable_) {
        if (b == binding && info.twin && info.hasMain
            && info.mainType != naturalType) {
            out = info;
            return true;
        }
    }
    return false;
}

// ============================================================================
// D3D12DescriptorSet — set 实例（shader-visible 堆连续区段）
// ============================================================================

D3D12DescriptorSet::D3D12DescriptorSet(RHIDeviceBase& device, const DescriptorSetDesc& desc)
    : RHIDescriptorSet(device, desc) {}

bool D3D12DescriptorSet::Initialize() {
    D3D12Device& dev = static_cast<D3D12Device&>(device_);
    D3D12DescriptorHeapManager& heaps = dev.GetDescriptorHeaps();
    D3D12DescriptorSetLayout* layout = dev.GetDescriptorSetLayout(layoutHandle_);
    if (!layout) return false;

    mainCount_ = layout->TotalDescriptorCount();
    samplerCount_ = layout->SamplerCount();
    if (mainCount_ > 0) {
        if (!heaps.AllocShaderVisible(mainCount_, baseSlot_)) {
            return false;
        }
    }
    if (samplerCount_ > 0) {
        // R22-S1：sampler 区段懒物化——创建时尚无写入内容，这里只建内容
        // 处方（全"未写"）；区间在首个 sampler 写入时按内容解析（共享/
        // 物化，D3D12Device::ResolveSamplerRegionForWrite）。原实现创建期
        // 即 AllocSamplerRange(samplerCount_)：init 期所有 set 落 slot 0，
        // 393-mesh 声明 Sponza 的 ~170 组 material set(1)/lit set(2) 加上
        // init 预置 set 共 512 个 sampler 描述符恰好打满每槽 512 → 第
        // 171 组 material set 创建失败（b115034 实测 "bump=512 need=1"）。
        // 内容共享后 init 消耗 = O(唯一 sampler 内容数)。
        samplerSrcSlots_.assign(samplerCount_, SamplerTableSharingPolicy::kUnwritten);
        samplerRegionShared_ = false;
    }
    // R21-C：分配戳 = (帧槽, 纪元) 双键——EnsureSetRegionCurrent 的时效
    // 判定依据（只比槽号的旧判定会放行隔周期回归的陈旧区段）。
    ownerSlot_ = dev.GetCurrentFrameIndex();
    ownerEpoch_ = heaps.SlotEpoch(ownerSlot_);
    return true;
}

void D3D12DescriptorSet::destroyImpl() {
    // 主堆区段与 sampler 线性区段（私有或共享）均随帧槽轮转整体回收——
    // 无逐槽释放动作（持久 sampler 对象槽位由 D3D12Sampler 自管；共享
    // 条目按内容存续，不随单个 set 析构撤除——R22-S1）。
}

// ============================================================================
// D3D12Sampler
// ============================================================================

bool D3D12Sampler::Initialize(ID3D12Device* device, D3D12DescriptorHeapManager& heaps,
                              const SamplerDesc& desc) {
    if (!device) return false;
    slot_ = heaps.AllocSampler();
    if (slot_ == D3D12DescriptorHeapManager::kInvalidSlot) return false;

    D3D12_SAMPLER_DESC s{};
    // F2-3（M2）：过滤器与比较函数走平台中立映射（D3D12StateMapping，
    // macOS 可单测）。比较谓词 = comparisonFunc != Never，与 VulkanSampler
    // 的 compareEnable 谓词逐字对齐（M1 版 "!= Always && != Unknown" 谓词
    // 在 Never/Always 两值上与 Vulkan 口径分歧，M2 修正——详见映射头注）。
    s.Filter = static_cast<D3D12_FILTER>(SelectD3D12SamplerFilter(desc));
    const auto address = [](TextureAddressMode m) -> D3D12_TEXTURE_ADDRESS_MODE {
        switch (m) {
            case TextureAddressMode::Wrap:       return static_cast<D3D12_TEXTURE_ADDRESS_MODE>(kD3D12TextureAddressMode_Wrap);
            case TextureAddressMode::Mirror:     return static_cast<D3D12_TEXTURE_ADDRESS_MODE>(kD3D12TextureAddressMode_Mirror);
            case TextureAddressMode::Clamp:      return static_cast<D3D12_TEXTURE_ADDRESS_MODE>(kD3D12TextureAddressMode_Clamp);
            case TextureAddressMode::Border:     return static_cast<D3D12_TEXTURE_ADDRESS_MODE>(kD3D12TextureAddressMode_Border);
            case TextureAddressMode::MirrorOnce: return static_cast<D3D12_TEXTURE_ADDRESS_MODE>(kD3D12TextureAddressMode_MirrorOnce);
            default:                             return static_cast<D3D12_TEXTURE_ADDRESS_MODE>(kD3D12TextureAddressMode_Wrap);
        }
    };
    s.AddressU = address(desc.addressU);
    s.AddressV = address(desc.addressV);
    s.AddressW = address(desc.addressW);
    s.MipLODBias = desc.mipLodBias;
    s.MaxAnisotropy = desc.maxAnisotropy > 1 ? desc.maxAnisotropy : 1;
    s.ComparisonFunc = static_cast<D3D12_COMPARISON_FUNC>(
        ToD3D12ComparisonFunc(desc.comparisonFunc));
    s.BorderColor[0] = desc.borderColor.x;
    s.BorderColor[1] = desc.borderColor.y;
    s.BorderColor[2] = desc.borderColor.z;
    s.BorderColor[3] = desc.borderColor.w;
    s.MinLOD = desc.minLod;
    s.MaxLOD = desc.maxLod;

    // R13/T1 双写：先写 shadow（持久槽位同时是未来 set 写入的拷贝源），
    // 再 shadow→visible（原实现直写 visible 堆，作源即 #654）。
    device->CreateSampler(&s, heaps.SamplerShadowCpuHandle(slot_));
    heaps.CopySamplerShadowToVisible(slot_);
    return true;
}

void D3D12Sampler::Destroy(D3D12DescriptorHeapManager& heaps) {
    if (slot_ != D3D12DescriptorHeapManager::kInvalidSlot) {
        heaps.FreeSampler(slot_);
        slot_ = D3D12DescriptorHeapManager::kInvalidSlot;
    }
}

} // namespace prism::graphics::rhi::d3d12

#endif // defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

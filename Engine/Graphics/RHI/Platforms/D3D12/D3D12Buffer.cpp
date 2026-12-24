// Windows-only: requires ENABLE_D3D12 (_WIN32)
//
// D3D12Buffer.cpp — buffer 资源实现（M1 F1-3）。
#include "D3D12Buffer.h"

#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

#include <cstdlib>
#include <cstring>

#include "D3D12Device.h"
#include "D3D12Upload.h"

#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::rhi::d3d12 {

namespace {
/// R16 埋点开关（默认关；PRIMAL_D3D12_API_TRACE=1 开）：buffer 资源创建
/// （size/heap/flags/hr）与宿主可见堆 UAV 改道逐条输出。日志走
/// PRIMAL_LOG（stderr），stdout 留给机器输出。与 D3D12Device.cpp 的
/// FRAME_TRACE/UPLOAD_TRACE 同款 env 门控。
bool ApiTraceEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("PRIMAL_D3D12_API_TRACE");
        return v && v[0] == '1';
    }();
    return enabled;
}
}  // namespace

// ============================================================================
// 构造 / 生命周期
// ============================================================================

D3D12Buffer::D3D12Buffer(D3D12Device& device, const BufferDesc& desc)
    : RHIResource(device, ResourceDesc(ResourceType::Buffer, ResourceUsage::None,
                                       desc.memoryUsage != GPUMemoryUsage::Unknown
                                           ? desc.memoryUsage : desc.usage,
                                       desc.size, desc.name.c_str())),
      bufferDesc_(desc) {
    // GPUMemoryUsage → heap type（memoryUsage 为兼容字段，Unknown 时回退 usage）。
    const GPUMemoryUsage mem =
        desc.memoryUsage != GPUMemoryUsage::Unknown ? desc.memoryUsage : desc.usage;
    switch (mem) {
        case GPUMemoryUsage::Staging:
        case GPUMemoryUsage::Dynamic:
            heapType_ = D3D12_HEAP_TYPE_UPLOAD;
            break;
        case GPUMemoryUsage::Readback:
            heapType_ = D3D12_HEAP_TYPE_READBACK;
            break;
        case GPUMemoryUsage::Static:
        case GPUMemoryUsage::Immutable:
        case GPUMemoryUsage::Unknown:
        case GPUMemoryUsage::SwapChain:
        default:
            heapType_ = D3D12_HEAP_TYPE_DEFAULT;
            break;
    }
}

D3D12Buffer::D3D12Buffer(D3D12Buffer&& other) noexcept
    : RHIResource(std::move(other)),
      resource_(std::move(other.resource_)),
      allocation_(other.allocation_),
      mappedPtr_(other.mappedPtr_),
      heapType_(other.heapType_),
      uavFlagged_(other.uavFlagged_),
      warnedMapUnsupported_(other.warnedMapUnsupported_),
      bufferDesc_(std::move(other.bufferDesc_)) {
    other.allocation_ = nullptr;
    other.mappedPtr_ = nullptr;
}

D3D12Buffer& D3D12Buffer::operator=(D3D12Buffer&& other) noexcept {
    if (this != &other) {
        RHIResource::operator=(std::move(other));
        resource_ = std::move(other.resource_);
        allocation_ = other.allocation_;
        mappedPtr_ = other.mappedPtr_;
        heapType_ = other.heapType_;
        uavFlagged_ = other.uavFlagged_;
        warnedMapUnsupported_ = other.warnedMapUnsupported_;
        bufferDesc_ = std::move(other.bufferDesc_);
        other.allocation_ = nullptr;
        other.mappedPtr_ = nullptr;
    }
    return *this;
}

D3D12Buffer::~D3D12Buffer() { destroyImpl(); }

bool D3D12Buffer::Initialize() {
    if (bufferDesc_.size == 0) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Buffer] Initialize failed: size is 0" << std::endl;
        return false;
    }
    D3D12Device& dev = static_cast<D3D12Device&>(device_);
    D3D12MA::Allocator* allocator = dev.GetD3D12MAAllocator();
    if (!allocator) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Buffer] D3D12MA allocator not initialized" << std::endl;
        return false;
    }

    // R16（2026-11-16，GPUDrivenDraw INVALID_CALL 设备移除根修）：bindFlags
    // 显式携带 ResourceUsage::UnorderedAccess 的 buffer 不允许留在
    // UPLOAD/READBACK 宿主堆——D3D12 契约 ALLOW_UNORDERED_ACCESS 与两类
    // 宿主堆互斥（下方 UAV 路由因此只在 DEFAULT 堆置位），而
    // updateDescriptorSetsImpl 对 UAV 行的 set 写入会直接对目标资源调
    // CreateUnorderedAccessView：资源无此标志即
    // CREATEUNORDEREDACCESSVIEW_INVALIDRESOURCE，实测即刻触发设备移除
    // GetDeviceRemovedReason()=DXGI_ERROR_INVALID_CALL(0x887A0001)（Windows
    // CI 三轮同点复现：GPUCulling 六族 UAV buffer 以 Dynamic→UPLOAD 堆
    // 创建，callCount==1 的 CreateDescriptorSets 即杀死设备；首个暴露点
    // 是其后 GPUDrivenDraw Global Buffers 的 CreateCommittedResource
    // hr=0x887A0005）。改道 DEFAULT 堆让 UAV 路由自然置位。CPU 直填路径
    // （持久 Map）随改道失效——该组合消费面已审计：GPUCulling 的
    // visibility/counter/list/debug 六族为 GPU 写（CPU map 点均带空指针
    // 护栏，ReadDebugData 无在用调用方）、NaniteStreaming request/feedback
    // 双族不在本测试窗口的绑定面。仅 BufferUsageFlags::Storage 位（无
    // 显式 UA 位）的宿主可见堆 buffer 不改道——GPUDrivenDraw 全局 buffer
    // 族为 SRV-only 消费 + UploadBuffer 经 Map 直填，改道会断填充路径。
    const bool explicitUav =
        (bufferDesc_.bindFlags & static_cast<u32>(ResourceUsage::UnorderedAccess)) != 0;
    if (explicitUav && heapType_ != D3D12_HEAP_TYPE_DEFAULT) {
        if (ApiTraceEnabled()) {
            PRIMAL_LOG_STREAM(Warn, "RHI")
                << "[D3D12Buffer] UAV bind flag on host heap -> rerouting to "
                   "DEFAULT+ALLOW_UNORDERED_ACCESS size="
                << bufferDesc_.size << " name='" << bufferDesc_.name << "'"
                << std::endl;
        }
        heapType_ = D3D12_HEAP_TYPE_DEFAULT;
    }

    D3D12MA::ALLOCATION_DESC allocDesc{};
    allocDesc.HeapType = heapType_;

    D3D12_RESOURCE_DESC resDesc{};
    resDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    resDesc.Alignment = 0;
    // M7 F7-7 静态终审修复：UPLOAD heap buffer 的资源宽度向上取整到 256B。
    // D3D12 CBV 契约：SizeInBytes 必须为 256 倍数且不得超出资源末尾——非 256
    // 倍数的 UBO（如 M4 light UBO 112B）在 updateDescriptorSetsImpl 按
    // round-up 造 CBV 时会越过未 padding 资源边界（debug-layer 必错、GBV
    // 越界读）。Vulkan 无此约束，共享宿主按逻辑尺寸创建；故 padding 只发生在
    // 资源本体，GetBufferDesc().size/写路径边界检查仍按逻辑尺寸。
    // DEFAULT-heap uniform buffers also need physical padding for their final CBV.
    const bool uniform = bufferDesc_.type == BufferType::Constant ||
        (bufferDesc_.bindFlags & (static_cast<u32>(BufferUsageFlags::Uniform) |
                                  static_cast<u32>(ResourceUsage::ConstantBuffer))) != 0;
    resDesc.Width = heapType_ == D3D12_HEAP_TYPE_UPLOAD || uniform
        ? ((bufferDesc_.size + 255) & ~u64(255))
        : bufferDesc_.size;
    resDesc.Height = 1;
    resDesc.DepthOrArraySize = 1;
    resDesc.MipLevels = 1;
    resDesc.Format = DXGI_FORMAT_UNKNOWN;
    resDesc.SampleDesc.Count = 1;
    resDesc.SampleDesc.Quality = 0;
    resDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    // R19-1(c) UAV 路由：DEFAULT 堆上显式 storage 语义的 buffer（bindFlags
    // 携 ResourceUsage::UnorderedAccess 或 BufferUsageFlags::Storage——引擎
    // UAV 写目标惯例位，如 GPUDrivenDrawPipeline 的 Indirect|Storage、
    // NaniteStreamingManager 的 UnorderedAccess、Neural 系读回环对偶位）
    // 创建带 ALLOW_UNORDERED_ACCESS。D3D12 契约：CreateUnorderedAccessView
    // 的目标资源必须带此标志，否则 CREATEUNORDEREDACCESSVIEW_INVALIDRESOURCE
    // 族失败（十九测 M5 argsBuf/counterBuf 在 #882 修后的下一炸点）。
    // 约束：①UAV 标志与 UPLOAD/READBACK 堆互斥 → 仅 DEFAULT 堆路由；
    // ②（R19 勘误，run 43887484324 frames 1-3 实证）buffer 的 COMMON 隐式
    // 提升/提交衰减不受 ALLOW_UNORDERED_ACCESS 影响——该限制属
    // non-simultaneous-access 纹理；既有"带标志须显式转换"的记载仅对
    // M5 那类经 tracker 显式流转的路径成立，零 op 隐式面照常合法。
    // Vulkan parity：BufferDescToVkUsage 对同两位映射
    // VK_BUFFER_USAGE_STORAGE_BUFFER_BIT（VulkanBuffer.cpp L66-79）——同
    // 输入两后端均产出 storage 能力，语义对齐（R15-1 教训：标志增补必须
    // 对齐 RHI 契约）。
    const bool storageSemantic =
        (bufferDesc_.bindFlags & static_cast<u32>(ResourceUsage::UnorderedAccess)) != 0 ||
        (bufferDesc_.bindFlags & static_cast<u32>(BufferUsageFlags::Storage)) != 0;
    resDesc.Flags =
        (heapType_ == D3D12_HEAP_TYPE_DEFAULT && storageSemantic)
            ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            : D3D12_RESOURCE_FLAG_NONE;
    // R17：按最终 Flags 记账——堆类型 ≠ 标志（DEFAULT 堆上无 storage 位的
    // buffer 无标志）。写入侧 fail-soft 判据消费本值（HasUavFlag）。
    uavFlagged_ =
        (resDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;

    // 初始状态按 heap type 规定值（见文件头映射表）。
    const D3D12_RESOURCE_STATES initialState =
        heapType_ == D3D12_HEAP_TYPE_UPLOAD   ? D3D12_RESOURCE_STATE_GENERIC_READ
        : heapType_ == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST
                                                : D3D12_RESOURCE_STATE_COMMON;

    Microsoft::WRL::ComPtr<ID3D12Resource> resource;
    HRESULT hr = allocator->CreateResource(&allocDesc, &resDesc, initialState,
                                           nullptr, &allocation_, IID_PPV_ARGS(&resource));
    if (ApiTraceEnabled()) {
        // R16 埋点：逐资源创建 trace（API 名+关键参数+hr）。CreateUnordered-
        // AccessView 类误用的窗口定位用——首个非 S_OK 的 CreateResource
        // （0x887A0005=设备已移除）之前的行为现此日志可逐条对齐。
        PRIMAL_LOG_STREAM(Info, "RHI")
            << "[D3D12ApiTrace] CreateCommittedResource(buffer) hr=0x"
            << std::hex << static_cast<unsigned long>(hr) << std::dec
            << " size=" << bufferDesc_.size
            << " heap=" << (heapType_ == D3D12_HEAP_TYPE_UPLOAD    ? "UPLOAD"
                            : heapType_ == D3D12_HEAP_TYPE_READBACK ? "READBACK"
                                                                    : "DEFAULT")
            << " uavFlag=" << ((resDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                                   ? 1
                                   : 0)
            << " name='" << bufferDesc_.name << "'" << std::endl;
    }
    if (FAILED(hr) || !resource) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Buffer] CreateResource failed hr=0x" << std::hex
            << static_cast<unsigned long>(hr) << std::dec << " size=" << bufferDesc_.size
            << " name='" << bufferDesc_.name << "'" << std::endl;
        allocation_ = nullptr;
        return false;
    }
    resource_ = std::move(resource);

    // UPLOAD/READBACK 持久映射 + 显式清零（避免 GPU 在 producer 写前读脏数据，
    // 与 VulkanBuffer 的 persistent-map 行为对齐）。
    if (heapType_ == D3D12_HEAP_TYPE_UPLOAD || heapType_ == D3D12_HEAP_TYPE_READBACK) {
        if (FAILED(resource_->Map(0, nullptr, &mappedPtr_)) || !mappedPtr_) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Buffer] persistent Map failed" << std::endl;
            return false;
        }
        std::memset(mappedPtr_, 0, bufferDesc_.size);
    }

    // Buffer 的 StateTracker 注册在设备侧 createBufferImpl（M5 F5-4：
    // UAV→INDIRECT_ARGUMENT 等 buffer 显式转换需 tracker 记账；COMMON 提
    // 升/提交边界衰减规则同 D3D12Buffer.h 文件头注释）。此处仅置 Ready。
    state_ = ResourceState::Ready;
    return true;
}

void D3D12Buffer::destroyImpl() {
    mappedData_ = nullptr;
    state_ = ResourceState::Destroyed;
    handle_ = handles::INVALID_RESOURCE;
    if (!resource_ && !allocation_) return;
    // GC 延迟释放（与 VulkanBuffer 的 DeferredDestroy vmaDestroyBuffer 同款
    // 护栏——in-flight 提交引用期间不释放）。
    Microsoft::WRL::ComPtr<ID3D12Resource> resource = std::move(resource_);
    D3D12MA::Allocation* allocation = allocation_;
    allocation_ = nullptr;
    mappedPtr_ = nullptr;
    device_.GetGarbageCollector().DeferredDestroy([resource, allocation]() {
        // ComPtr/allocation 各持一份引用（CreateResource 契约），均需释放。
        if (allocation) allocation->Release();
    });
}

// ============================================================================
// 映射 / 更新
// ============================================================================

void* D3D12Buffer::mapImpl(u64 offset, u64 /*size*/) {
    if (mappedPtr_) return static_cast<u8*>(mappedPtr_) + offset;
    if (!warnedMapUnsupported_) {
        warnedMapUnsupported_ = true;
        PRIMAL_LOG_STREAM(Warn, "RHI")
            << "[D3D12Buffer] Map on DEFAULT-heap buffer unsupported "
            << "(use UpdateData staging path) name='" << bufferDesc_.name << "'" << std::endl;
    }
    return nullptr;
}

void D3D12Buffer::unmapImpl() {
    // 持久映射：no-op（与 Vulkan VMA persistent-map 语义一致）。
}

bool D3D12Buffer::updateDataImpl(const void* data, u64 size, u64 offset) {
    if (!data || size == 0 || offset > bufferDesc_.size || size > bufferDesc_.size - offset) return false;
    if (!resource_) return false;
    D3D12Device& dev = static_cast<D3D12Device&>(device_);

    if (mappedPtr_) {
        // UPLOAD/READBACK：直接写持久映射。
        std::memcpy(static_cast<u8*>(mappedPtr_) + offset, data, size);
        return true;
    }
    // DEFAULT heap：走设备上传环（帧内排队 / 帧外阻塞）。
    return dev.UploadBufferDataViaRing(resource_.Get(), data, size, offset);
}

} // namespace prism::graphics::rhi::d3d12

#endif // defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

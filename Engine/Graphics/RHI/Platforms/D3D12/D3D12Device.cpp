// Windows-only: requires ENABLE_D3D12 (_WIN32)
//
// D3D12Device.cpp — D3D12 设备实现（M0 F0-8 闭环 + M1 全资源层接线）。
#include "D3D12Device.h"
#include <algorithm>

#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "D3D12Format.h"
#include "D3D12DescriptorSlotPolicy.h"
#include "../../Core/FenceWait.h"

#include "Engine/Common/CoreLogStream.h"
#include "D3D12TwinAudit.h"
#include "Graphics/RenderGraph/RHICaptureBridge.h"

namespace primal::graphics::rhicapture {
namespace {
bool ResolveTextureD3D12(rhi::RHIDeviceBase& base, rhi::ResourceHandle handle, TextureResolve& out) {
    if (base.GetPlatform() != rhi::RHIPlatform::D3D12) return false;
    auto& device = static_cast<rhi::D3D12Device&>(base);
    auto* texture = device.GetTexture(handle);
    if (!texture) return false;
    out.isTexture = true;
    out.hasNativeImage = texture->GetNativeResource() != nullptr;
    out.desc = texture->GetTextureDesc();
    base.GetTextureSize(handle, out.width, out.height);
    return true;
}
const bool kD3D12TextureResolverRegistered =
    (RegisterTextureResolver(rhi::RHIPlatform::D3D12, &ResolveTextureD3D12), true);
} // namespace
} // namespace primal::graphics::rhicapture

#if defined(PRIMAL_D3D12_AGILITY_RUNTIME) && PRIMAL_D3D12_AGILITY_RUNTIME
// Agility SDK 运行时导出（Engine/CMakeLists.txt 动态接入链在场时定义）：
// D3D12 系统运行时按二进制的 D3D12SDKVersion 导出值选择 side-load 的
// <exe 目录>\D3D12\D3D12Core.dll（官方 Agility 集成约定；R9 起该 DLL 由
// primal_stage_d3d12_agility() 逐 exe POST_BUILD 暂存到各自
// $<TARGET_FILE_DIR>/D3D12/——见 Engine/CMakeLists 暂存钩子注释）。本 TU 经
// RHIDeviceFactory（CreateRHIDevice → new D3D12Device）必然被静态库链接
// 拉入，导出稳定可见。离线回退路径（PRIMAL_D3D12_AGILITY_RUNTIME=0）不
// 导出——无 side-load DLL 时导出反而令 d3d12.dll 找 .\D3D12\ 失败。
// R9：补齐官方契约的第二导出 D3D12SDKPath（D3D12 Redistributable 规范：
// Agility side-load 需 D3D12SDKVersion + D3D12SDKPath 两个导出，缺 SDKPath
// 时加载器只采样到系统 d3d12.dll——八测 dumpbin 实证本 TU 只导出了
// SDKVersion）。窄字面量而非官方样例的 u8"..."：C++20 下 u8 字面量是
// const char8_t[]，赋给 const char* 为 ill-formed（legacy D3D12Core.cpp 的
// u8 版本自 F0-3 起已排除出构建）；字节内容与官方 u8 版逐字一致（纯 ASCII）。
extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
#endif

namespace primal::graphics::rhi {

using Microsoft::WRL::ComPtr;

namespace {

bool EnvFlag(const char* name) {
    const char* v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
}

// P1 gates opt in at process startup. Product runs keep their existing filters.
bool P1ChecksInfoQueue() {
    static const bool enabled = EnvFlag("PRIMAL_P1_D3D12_SCENE") || EnvFlag("PRIMAL_P1_PLAYER");
    return enabled;
}

// The debug layer may already have processed messages while creating
// the device. Capture the SDK's actual filter before installing ours. A
// denied count alone says nothing about which severities could be lost.
bool TraceP1StorageFilter(ID3D12InfoQueue& queue, bool installed, u64 initialDenied) {
    SIZE_T bytes = 0;
    if (FAILED(queue.GetStorageFilter(nullptr, &bytes)) ||
        bytes < sizeof(D3D12_INFO_QUEUE_FILTER) || bytes > 65536) return false;
    utl::vector<u64> storage((bytes + sizeof(u64) - 1) / sizeof(u64));
    auto* filter = reinterpret_cast<D3D12_INFO_QUEUE_FILTER*>(storage.data());
    if (FAILED(queue.GetStorageFilter(filter, &bytes)) || bytes < sizeof(*filter)) return false;

    std::string fields;
    auto append = [&](const char* name, UINT count, const auto* items) {
        fields += name;
        if (!count) fields += "-";
        for (UINT i = 0; i < count; ++i) {
            if (i) fields += ',';
            fields += std::to_string(static_cast<UINT>(items[i]));
        }
    };
    auto describe = [&](const D3D12_INFO_QUEUE_FILTER_DESC& desc) {
        append(" categories=", desc.NumCategories, desc.pCategoryList);
        append(" severities=", desc.NumSeverities, desc.pSeverityList);
        append(" ids=", desc.NumIDs, desc.pIDList);
        return desc.NumCategories == 0 && desc.NumSeverities == 0 && desc.NumIDs == 0;
    };
    fields += "allow";
    const bool emptyAllow = describe(filter->AllowList);
    fields += " deny";
    const bool emptyDeny = describe(filter->DenyList);
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
        << "[P1StorageFilter] " << (installed ? "installed" : "initial")
        << " depth=" << queue.GetStorageFilterStackSize() << " " << fields
        << " denied=" << queue.GetNumMessagesDeniedByStorageFilter()
        << " discarded=" << queue.GetNumMessagesDiscardedByMessageCountLimit()
        << " stored=" << queue.GetNumStoredMessages() << std::endl;
    // No blanket exemption for messages denied during initialization.
    // Only an SDK filter denying INFO alone can explain nonzero initial
    // counts without losing WARNING, ERROR or CORRUPTION messages.
    if (!emptyAllow || queue.GetNumMessagesDiscardedByMessageCountLimit() ||
        queue.GetNumMessagesDeniedByStorageFilter() != initialDenied) return false;
    if (installed) return emptyDeny && queue.GetStorageFilterStackSize() == 2;
    const auto& deny = filter->DenyList;
    const bool infoOnly = !deny.NumCategories && !deny.NumIDs && deny.NumSeverities == 1 &&
        deny.pSeverityList && deny.pSeverityList[0] == D3D12_MESSAGE_SEVERITY_INFO;
    return queue.GetStorageFilterStackSize() == 1 && (infoOnly || (emptyDeny && !initialDenied));
}

/// R21-D：默认开启类 env 的显式关闭判定（"0"=关，未设/其他值=默认开）。
bool EnvFlagDisabled(const char* name) {
    const char* v = std::getenv(name);
    return v && std::strcmp(v, "0") == 0;
}

/// R21-C 帧级埋点开关（默认关；PRIMAL_D3D12_FRAME_TRACE=1 开）。逐帧/
/// 逐提交输出：描述符堆 bump/纪元/迁移、上传环 offset/fence、fence 目标
/// 值、backbuffer 重建事件——Windows 侧黑帧帧号与设备侧事件对齐用。
/// 日志走 PRIMAL_LOG（stderr），stdout 留给机器输出。
bool FrameTraceEnabled() {
    static const bool enabled = EnvFlag("PRIMAL_D3D12_FRAME_TRACE");
    return enabled;
}

/// R16 埋点开关（默认关；PRIMAL_D3D12_API_TRACE=1 开）：UAV set 写入
/// （CreateUnorderedAccessView 逐调用参数）与 buffer 资源创建 trace
/// （D3D12Buffer.cpp 同名开关联动）——INVALID_CALL 设备移除窗口的逐
/// API 对齐用。首个非 S_OK 调用之前的完整行为从 stderr 可逐条复原。
bool ApiTraceEnabled() {
    static const bool enabled = EnvFlag("PRIMAL_D3D12_API_TRACE");
    return enabled;
}

/// R21-D：InfoQueue 存储消息总数上限（SetMessageCountLimit 语义 = 队列总
/// 容量而非每类上限；满后新消息把最旧消息挤出——MSDN）。512 → 65536
/// （d3d12-blackfix）：真硬件 debug 层 init 期刷量可超 512，init 尾 drain
/// 前 9 条消息被挤丢且内容永不可见；抬容量保 init 期全量可见。每次 drain
/// 清空，正常轮次远低于此。
constexpr u64 kInfoQueueMessageLimit = 65536;
/// R21-D：单条验证消息文本截断上限（D3D12 消息偶有超长；截断保一行）。
constexpr size_t kInfoQueueTextLimit = 400;

/// DataFormat → 每 texel 字节数（与 D3D12Texture.cpp 的本地表一致；设备侧
/// 上传路径使用）。
u64 BytesPerTexel(DataFormat format) {
    switch (format) {
        case DataFormat::R8_UNorm: case DataFormat::R8_SNorm:
        case DataFormat::R8_UInt:  case DataFormat::R8_SInt:
            return 1;
        case DataFormat::R16_UNorm: case DataFormat::R16_SNorm:
        case DataFormat::R16_UInt:  case DataFormat::R16_SInt:
        case DataFormat::R16_Float:
        case DataFormat::RG8_UNorm: case DataFormat::RG8_SNorm:
        case DataFormat::RG8_UInt:  case DataFormat::RG8_SInt:
            return 2;
        case DataFormat::R32_UNorm: case DataFormat::R32_SNorm:
        case DataFormat::R32_UInt:  case DataFormat::R32_SInt:
        case DataFormat::R32_Float:
        case DataFormat::RG16_UNorm: case DataFormat::RG16_SNorm:
        case DataFormat::RG16_UInt:  case DataFormat::RG16_SInt:
        case DataFormat::RG16_Float:
        case DataFormat::BGRA8_UNorm: case DataFormat::BGRA8_UInt:
        case DataFormat::BGRA8_SInt:
        case DataFormat::RG8B8A8_UNorm: case DataFormat::RG8B8A8_SNorm:
        case DataFormat::RG8B8A8_UInt:  case DataFormat::RG8B8A8_SInt:
        case DataFormat::RGBA8_UNorm: case DataFormat::RGBA8_SNorm:
        case DataFormat::RGBA8_UInt:  case DataFormat::RGBA8_SInt:
        case DataFormat::RGBA8_sRGB:
        case DataFormat::D32_Float:
            return 4;
        case DataFormat::RG32_UNorm: case DataFormat::RG32_SNorm:
        case DataFormat::RG32_UInt:  case DataFormat::RG32_SInt:
        case DataFormat::RG32_Float:
        case DataFormat::RGB32_UNorm: case DataFormat::RGB32_SNorm:
        case DataFormat::RGB32_UInt:  case DataFormat::RGB32_SInt:
        case DataFormat::RGB32_Float:
        case DataFormat::RGBA16_UNorm: case DataFormat::RGBA16_SNorm:
        case DataFormat::RGBA16_UInt:  case DataFormat::RGBA16_SInt:
        case DataFormat::RGBA16_Float:
            return 8;
        case DataFormat::RGBA32_UNorm: case DataFormat::RGBA32_SNorm:
        case DataFormat::RGBA32_UInt:  case DataFormat::RGBA32_SInt:
        case DataFormat::RGBA32_Float:
            return 16;
        default:
            return 0;  // 压缩/24-bit/深度双平面/Unknown
    }
}

} // namespace

D3D12Device::D3D12Device(const DeviceDesc& desc)
    : RHIDevice<D3D12Device>(desc) {}

D3D12Device::~D3D12Device() {
    // Shutdown 由 CRTP 基类在 isValid_ 时调用；析构兜底。
    if (IsValid()) Shutdown();
}

// ============================================================================
// M0 最小闭环：initializeImpl = debug layer -> adapter -> device+queue ->
// fence -> allocator -> M1 资源层子系统
// ============================================================================

bool D3D12Device::initializeImpl() {
    // R8 分阶段埋点（八测定时超时定位用）：每阶段入口一行 Info 日志
    //（stderr，PRIMAL_LOG_STREAM 自带缓冲；日志尾部最后一行 = 挂起阶段）。
#if defined(PRIMAL_D3D12_AGILITY_RUNTIME) && PRIMAL_D3D12_AGILITY_RUNTIME
    constexpr const char* kAgilityRuntime = "1";
#else
    constexpr const char* kAgilityRuntime = "0";
#endif
    // R7：debug/validation 打实际决策结果而非 desc_ 原始标志。决策链 =
    // enableDebugLayer()：desc 双关全假不创建；PRIMAL_D3D12_VALIDATION=0
    // 诊断 lane 完全跳过（debug 层/GBV/InfoQueue 一并缺席）。此前照抄
    // desc_ 令 VALIDATION=0 时 stage 0 打 "debug=1, validation=1"，与下方
    // lane 的 "NOT created" 口径矛盾。无独立 PRIMAL_D3D12_DEBUG 开关
    //（debug/validation 共用 VALIDATION lane；GBV 另由 PRIMAL_D3D12_GBV
    // opt-in），两标志同值 = "本次 init 是否创建 debug 层"。
    const bool validationLaneOff = EnvFlagDisabled("PRIMAL_D3D12_VALIDATION");
    const bool debugLayerEnabled =
        (desc_.enableDebug || desc_.enableValidation) && !validationLaneOff;
    if (P1ChecksInfoQueue() && (!debugLayerEnabled || EnvFlagDisabled("PRIMAL_D3D12_ERROR_LOG"))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] P1 requires debug layer and validation logging";
        return false;
    }
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
        << "[D3D12:init] stage 0 enter (agility_runtime=" << kAgilityRuntime
        << ", debug=" << (debugLayerEnabled ? 1 : 0)
        << ", validation=" << (debugLayerEnabled ? 1 : 0)
        << ", warp_env=" << (EnvFlag("PRIMAL_D3D12_WARP") ? 1 : 0)
        << ", gbv_env=" << (EnvFlag("PRIMAL_D3D12_GBV") ? 1 : 0) << ")" << std::endl;
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 1 debug layer" << std::endl;
    if (!enableDebugLayer()) return false;
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 2 adapter selection" << std::endl;
    if (!selectAdapter()) return false;
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 3 device + queue" << std::endl;
    if (!createDeviceAndQueue()) return false;
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 4 fence pool" << std::endl;
    if (!fencePool_.Initialize(device_.Get())) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] fence pool init failed" << std::endl;
        return false;
    }
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 5 allocator" << std::endl;
    if (!createAllocator()) return false;
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 6 resource subsystems" << std::endl;
    if (!createResourceSubsystems()) return false;
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 7 capability query" << std::endl;

    // M5 F5-3：descriptor indexing 能力真实查询（初始化期一次，缓存结果；
    // CheckFeatureSupport 失败=能力未知 → 按 tier0/不支持处理，不静默）。
    // [R6/Windows] ①D3D12_FEATURE_DATA_D3D12_OPTIONS 无 MaxDescriptorHeapSize
    // 字段（真头核对：vendored dxsdk d3d12.h L2095-2112 与官方 DirectX-Headers
    // 均 0 命中）——bindless 规模上限改记 ResourceBindingTier（Tier>=2 即无界
    // 数组；shader-visible 堆上限是 tier 决定的常量，非 feature 查询项），
    // 删除该查询。②TypedUAVLoadAdditionalFormats 在 OPTIONS（v1）不在
    // OPTIONS3（真头：OPTIONS v1 L2914 命中；OPTIONS3 五字段无此名）——
    // 查询迁入本块合并，避免重复 CheckFeatureSupport。
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
        if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS,
                                                   &options, sizeof(options)))) {
            resourceBindingTier_ = options.ResourceBindingTier;
            // 判定语义对齐 VulkanDevice（"引擎消费路径可用"而非 tier 透传）：
            // Tier>=2 = 无界描述符数组 + shader 内动态/非一致索引可用。
            // Tier 1 仅静态索引数组（等价 Vulkan 未开 descriptorIndexing）。
            descriptorIndexingSupported_ =
                options.ResourceBindingTier >= D3D12_RESOURCE_BINDING_TIER_2;
            // M6 F6-2/F6-3：类型化 UAV 附加格式（RGBA16F/RG16F 等 typed UAV
            // load/store 的先决能力；D3D12 仅保证 R32_FLOAT/UINT/SINT 三格式）。
            // 消费点：D3D12Texture 对需附加格式的 UAV 纹理显式失败（fail 语义）。
            typedUavAdditionalFormats_ = options.TypedUAVLoadAdditionalFormats != 0;
            PRIMAL_LOG_STREAM(Info, "RHI")
                << "[D3D12Device] descriptor indexing (ResourceBindingTier="
                << u32(options.ResourceBindingTier)
                << ", TypedUAVLoadAdditionalFormats="
                << (typedUavAdditionalFormats_ ? "yes" : "no")
                << ") — " << (descriptorIndexingSupported_ ? "enabled" : "NOT supported (tier<2)")
                << std::endl;
        } else {
            resourceBindingTier_ = 0;
            descriptorIndexingSupported_ = false;
            typedUavAdditionalFormats_ = false;
            PRIMAL_LOG_STREAM(Warn, "RHI")
                << "[D3D12Device] OPTIONS CheckFeatureSupport failed — "
                   "descriptor indexing + typed UAV additional formats "
                   "reported NOT supported" << std::endl;
        }
        PRIMAL_LOG_STREAM(Info, "RHI")
            << "[D3D12Device] typed UAV additional formats — "
            << (typedUavAdditionalFormats_
                    ? "enabled (RGBA16F/RG16F UAV load/store ok)"
                    : "NOT supported (typed UAV beyond R32_* family will fail)")
            << std::endl;
    }

    // M0 §5.1 教训：注册式桥的链接锚点（防静态库裁剪；幂等）。
    EnsureD3D12BackendLinksLinked();

    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 8 device removal check" << std::endl;
    // 首次设备丢失检查：创建即失败时带原因上报。
    const HRESULT reason = device_->GetDeviceRemovedReason();
    if (reason != S_OK) {
        reportDeviceRemoval(reason);
        return false;
    }
    PRIMAL_LOG_STREAM(Info, "RHI") << "[D3D12Device] initialized (M1 resource layer)"
        << (warp_ ? " (WARP)" : "") << std::endl;
    // R21-D：init 尾 drain——宿主 init 期（纹理/buffer/管线创建）到达的
    // 验证消息在首帧开始前落盘。
    DrainInfoQueueMessages("init");
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 9 done" << std::endl;
    return true;
}

bool D3D12Device::enableDebugLayer() {
    if (!desc_.enableDebug && !desc_.enableValidation) return true;

    // R21-D 诊断 lane：PRIMAL_D3D12_VALIDATION=0 完全跳过 debug 层创建
    //（CPU 验证 + InfoQueue + GBV 一并缺席）。用途：`D3D12SDKLayers+0xf2d3e`
    // 处层内 AV 跨二十测稳定复现时，区分"引擎野指针先行"（VALIDATION=0
    // 仍崩=崩点在引擎侧）与"验证器对坏输入崩"（VALIDATION=0 不崩=层内
    // 崩，靠 ERROR_LOG 收集的消息定位坏输入）。仅诊断 lane——默认仍创建
    // 验证层（验证错误可见性是排障生命线）。
    if (EnvFlagDisabled("PRIMAL_D3D12_VALIDATION")) {
        PRIMAL_LOG_STREAM(Warn, "RHI")
            << "[D3D12Device] PRIMAL_D3D12_VALIDATION=0 diagnostic lane: "
               "debug layer/GBV/InfoQueue NOT created (no validation; stage 0 "
               "debug/validation flags report 0 accordingly — R7)" << std::endl;
        return true;
    }

    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 1.1 D3D12GetDebugInterface" << std::endl;
    ComPtr<ID3D12Debug> debug0;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug0)))) {
        debug0->EnableDebugLayer();
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 1.2 debug layer enabled" << std::endl;
    } else {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] D3D12GetDebugInterface failed (debug tools missing?)" << std::endl;
        return false;  // fail-fast：请求了 debug 但拿不到 → 初始化失败
    }

    // GBV：仅显式 enableValidation 且 PRIMAL_D3D12_GBV=1（R19-4 默认翻转，
    // 2026-11-05 十八测证据链）。十八测 M3/M4/M6 以 0xC0000005 退出，
    // first-chance 调试器栈落在 **D3D12SDKLayers.dll 内部**
    // （SetD3DDebugLayerStartupOptions+0xf2d3e——非引擎代码帧）；同一 exe
    // 同一 init（宿主对六阶段一律 enableValidation=true → GBV on），仅
    // RHI_TEST_POST=1 的阶段崩（m1/m2 无 POST 链跑到 #849 读回点；m5 有
    // POST 但剔除链更早 #882 退出）——GBV 对 post 链 instrument 时
    // SDKLayers 1.611.2 内部 AV（引擎侧该链输入经 R19-4 静态审查无越界，
    // 见 runbook §28-4）。处置=GBV 改 opt-in：CPU 调试层（error 检出 +
    // InfoQueue 断点，#849/#882/#654/#538 全靠它）默认不变；需要 GPU 侧
    // 验证时显式 PRIMAL_D3D12_GBV=1 复现/定位。
    if (desc_.enableValidation && EnvFlag("PRIMAL_D3D12_GBV")) {
        if (SUCCEEDED(debug0.As(&debugController_))) {  // ComPtr::As -> QI ID3D12Debug1
            debugController_->SetEnableGPUBasedValidation(TRUE);
            debugController_->SetEnableSynchronizedCommandQueueValidation(TRUE);
        } else {
            PRIMAL_LOG_STREAM(Warn, "RHI")
                << "[D3D12Device] ID3D12Debug1 unavailable: GBV off" << std::endl;
        }
    } else if (desc_.enableValidation) {
        PRIMAL_LOG_STREAM(Warn, "RHI")
            << "[D3D12Device] GBV off (default; set PRIMAL_D3D12_GBV=1 to "
               "force) — 18th-test M3/M4/M6 crashed inside D3D12SDKLayers.dll "
               "with GBV on (R19-4; see runbook 28-4)" << std::endl;
    }
    return true;
}

bool D3D12Device::selectAdapter() {
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&dxgiFactory_)))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] CreateDXGIFactory2 failed" << std::endl;
        return false;
    }
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 2.0 DXGI factory created" << std::endl;

    // WARP 回退：PRIMAL_D3D12_WARP=1 强制软件适配器（CI / 无 GPU 场景）。
    if (EnvFlag("PRIMAL_D3D12_WARP")) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 2.1w EnumWarpAdapter" << std::endl;
        ComPtr<IDXGIAdapter> warp;
        if (SUCCEEDED(dxgiFactory_->EnumWarpAdapter(IID_PPV_ARGS(&warp)))
            && SUCCEEDED(warp.As(&adapter_))) {
            warp_ = true;
            return true;
        }
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] WARP requested but EnumWarpAdapter failed" << std::endl;
        return false;
    }

    // 硬件适配器：按 desc_.adapterIndex 选；越界/枚举耗尽 → 回退索引 0，
    // 仍失败 → WARP 兜底（显式记录，不静默）。
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
        << "[D3D12:init] stage 2.1 hardware adapter enum (want index "
        << desc_.adapterIndex << ")" << std::endl;
    ComPtr<IDXGIAdapter1> candidate;
    u32 index = 0;
    bool found = false;
    // R8 修正：原循环条件 `hr != DXGI_ERROR_NOT_FOUND` 把任何非 NOT_FOUND 的
    // 持续失败（INVALID_CALL/E_FAIL 等）当作"继续枚举" → 无限循环（八测
    // 补 DLL 后定时超时的静态挂起嫌疑之一）。标准形式 = SUCCEEDED 终止。
    while (SUCCEEDED(dxgiFactory_->EnumAdapterByGpuPreference(
               index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&candidate)))) {
        if (index == desc_.adapterIndex) {
            DXGI_ADAPTER_DESC1 desc1{};
            candidate->GetDesc1(&desc1);
            if ((desc1.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
                found = SUCCEEDED(candidate.As(&adapter_));
                break;
            }
        }
        ++index;
    }
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
        << "[D3D12:init] stage 2.2 enum done (last_index=" << index
        << ", found=" << (found ? 1 : 0) << ")" << std::endl;
    if (!found) {
        PRIMAL_LOG_STREAM(Warn, "RHI")
            << "[D3D12Device] adapter " << desc_.adapterIndex
            << " unavailable; falling back to WARP" << std::endl;
        ComPtr<IDXGIAdapter> warp;
        if (SUCCEEDED(dxgiFactory_->EnumWarpAdapter(IID_PPV_ARGS(&warp)))
            && SUCCEEDED(warp.As(&adapter_))) {
            warp_ = true;
            return true;
        }
        return false;
    }
    return true;
}

bool D3D12Device::createDeviceAndQueue() {
    // D3D_FEATURE_LEVEL_12_0 起步（Master Plan：对等 Vulkan 1.2 级功能面）。
    const D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0,
    };
    HRESULT hr = E_FAIL;
    for (const D3D_FEATURE_LEVEL level : levels) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12:init] stage 3.1 D3D12CreateDevice (FL=0x"
            << std::hex << static_cast<unsigned long>(level) << std::dec
            << ", adapter=" << (warp_ ? "WARP" : "hw") << ")" << std::endl;
        hr = D3D12CreateDevice(adapter_.Get(), level, IID_PPV_ARGS(&device_));
        if (SUCCEEDED(hr)) break;
    }
    if (FAILED(hr)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] D3D12CreateDevice failed hr=0x"
            << std::hex << static_cast<unsigned long>(hr) << std::dec << std::endl;
        return false;
    }
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 3.2 device created" << std::endl;

    // R21-D InfoQueue 消息通道（验证错误可见化）：debug/验证开启时建立
    // 消息存储（允许 ERROR/WARNING 入队 + 上限 512 防刷爆），错误经
    // DrainInfoQueueMessages 落 stderr（见该函数）。break-on-error 由原
    // "恒开"改 env opt-in（PRIMAL_D3D12_BREAK_ON_ERROR=1）：无调试器的
    // 正常跑里 break = SDKLayers RaiseException(0x87A) 直接杀进程且
    // stdout/stderr 无任何 D3D12 ERROR 文本（debug 层走 OutputDebugString，
    // 无人收集）——二十测 M3/M4/M6 的 0x87A 即此路径；默认不 break 让
    // 消息进存储被 drain，调试器下需要断点时显式开。
    // PRIMAL_D3D12_VALIDATION=0 诊断 lane 下跳过（无 debug 层 → QI 必败，
    // 显式跳过避免误导性的设置尝试日志）。
    if ((desc_.enableDebug || desc_.enableValidation)
        && !EnvFlagDisabled("PRIMAL_D3D12_VALIDATION")) {
        if (SUCCEEDED(device_.As(&infoQueue_))) {
            if (P1ChecksInfoQueue()) {
                infoQueueInitialDenied_ = infoQueue_->GetNumMessagesDeniedByStorageFilter();
                infoQueueWarnings_ = infoQueueErrors_ = infoQueueUnreadable_ = infoQueueChecks_ = 0;
                infoQueueLastDiscarded_ = 0;
                infoQueueWarningCounts_.clear();
            }
            if (P1ChecksInfoQueue() && !TraceP1StorageFilter(*infoQueue_.Get(), false, infoQueueInitialDenied_)) {
                PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] P1 InfoQueue filter unavailable";
                return false;
            }
            // 不动现有 OutputDebugString 输出（FALSE=默认值，显式声明意图）。
            infoQueue_->SetMuteDebugOutput(FALSE);
            // storage 允许层：空过滤（无 deny 项）= ERROR/WARNING/INFO 全入
            // 存储；总量上限见 kInfoQueueMessageLimit（满后最旧被新消息挤出，
            // 抬至 65536 防真硬件 init 期刷量挤丢——d3d12-blackfix）。
            if (P1ChecksInfoQueue()) {
                // Record pre-existing losses before installing the filters. Never
                // subtract them from the counters reported at drain or capture.
                PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
                    << "[P1InfoQueue] before_filters denied=" << infoQueue_->GetNumMessagesDeniedByStorageFilter()
                    << " discarded=" << infoQueue_->GetNumMessagesDiscardedByMessageCountLimit()
                    << " stored=" << infoQueue_->GetNumStoredMessages();
                if (FAILED(infoQueue_->PushEmptyStorageFilter()) ||
                    FAILED(infoQueue_->PushEmptyRetrievalFilter()) ||
                    FAILED(infoQueue_->SetMessageCountLimit(kInfoQueueMessageLimit)) ||
                    !TraceP1StorageFilter(*infoQueue_.Get(), true, infoQueueInitialDenied_)) {
                    PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] P1 InfoQueue setup failed";
                    return false;
                }
                // Keep the raw cumulative count for DXGI and every drain.
                infoQueueLastDenied_ = infoQueueInitialDenied_;
            } else {
                D3D12_INFO_QUEUE_FILTER allowAll{};
                (void)infoQueue_->PushStorageFilter(&allowAll);
                (void)infoQueue_->SetMessageCountLimit(kInfoQueueMessageLimit);
            }
            // break 语义：CORRUPTION/ERROR 同门（默认关）；WARNING 恒不 break。
            const BOOL breakOnError = EnvFlag("PRIMAL_D3D12_BREAK_ON_ERROR") ? TRUE : FALSE;
            infoQueue_->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, breakOnError);
            infoQueue_->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, breakOnError);
            infoQueue_->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_WARNING, FALSE);
        } else {
            if (P1ChecksInfoQueue()) {
                PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] ID3D12InfoQueue unavailable for P1";
                return false;
            }
            PRIMAL_LOG_STREAM(Warn, "RHI")
                << "[D3D12Device] ID3D12InfoQueue unavailable — validation "
                   "errors will NOT be collected/logged" << std::endl;
        }
    }

    D3D12_COMMAND_QUEUE_DESC queueDesc{};
    queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;   // M1 单 DIRECT 队列
    queueDesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    queueDesc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    queueDesc.NodeMask = 0;
    if (FAILED(device_->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&graphicsQueue_)))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] DIRECT queue creation failed" << std::endl;
        return false;
    }
    u64 freqHz = 0;
    if (SUCCEEDED(graphicsQueue_->GetTimestampFrequency(&freqHz)) && freqHz > 0) {
        timestampFrequencyHz_ = freqHz;
        timestampPeriodNs_ = 1e9 / static_cast<double>(freqHz);
    } else {
        timestampFrequencyHz_ = 0;
        timestampPeriodNs_ = 0.0;
        PRIMAL_LOG_STREAM(Warn, "RHI.D3D12")
            << "[D3D12Device] GetTimestampFrequency unavailable or zero — GPU timestamps marked invalid" << std::endl;
    }
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
        << "[D3D12:init] stage 3.3 DIRECT queue created (timestampFreqHz="
        << timestampFrequencyHz_ << ", periodNs=" << timestampPeriodNs_ << ")" << std::endl;
    return true;
}

void D3D12Device::FinishValidationObservation() {
    if (!infoQueue_ || !P1ChecksInfoQueue()) return;
    DrainInfoQueueMessages("shutdown");
    for (const auto& [id, count] : infoQueueWarningCounts_) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[P1WarningCount] id=" << id
            << " count=" << count << std::endl;
    }
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
        << "[P1ValidationEnd] checks=" << infoQueueChecks_
        << " denied=" << infoQueue_->GetNumMessagesDeniedByStorageFilter()
        << " discarded=" << infoQueue_->GetNumMessagesDiscardedByMessageCountLimit()
        << " unreadable=" << infoQueueUnreadable_ << " warnings=" << infoQueueWarnings_
        << " errors=" << infoQueueErrors_ << std::endl;
}

void D3D12Device::DrainInfoQueueMessages(const char* context) {
    // R21-D 验证错误可见化通道：把 debug 层 InfoQueue 已存储的
    // ERROR/CORRUPTION 消息经 PRIMAL_LOG(Error) 落 stderr（含 message id
    // ——定位锚，对齐 runbook 的 #849/#882/#654/#538 引用惯例 + 截断文本）。
    // init drain（context=="init"）额外落 WARNING 全文 + INFO 计数（见下）。
    // 默认开（PRIMAL_D3D12_ERROR_LOG=0 显式关——验证错误必须可见是排障
    // 生命线）；infoQueue_ 为空（debug 层关 / VALIDATION=0 lane）零开销直返。
    if (!infoQueue_ || EnvFlagDisabled("PRIMAL_D3D12_ERROR_LOG")) return;

    // init 尾 drain（context=="init"）额外落 WARNING 全文 + INFO 计数摘要：
    // init 期是资源/管线创建的刷量主窗口，WARNING 常是 ERROR 的前置线索
    // （d3d12-blackfix：9 条 init 消息被挤出后永不可见）。热路径
    // （beginFrame/pre+post-execute）维持只打 ERROR/CORRUPTION 不变。用
    // context 判定而非加签名参数：本修复不动头文件。
    const bool verboseInit = context && std::strcmp(context, "init") == 0;
    u64 infoCount = 0, unreadable = 0;
    const u64 count = infoQueue_->GetNumStoredMessages();
    for (u64 i = 0; i < count; ++i) {
        SIZE_T size = 0;
        if (FAILED(infoQueue_->GetMessage(i, nullptr, &size)) || size < sizeof(D3D12_MESSAGE)) {
            ++unreadable;
            continue;
        }
        std::string buffer(size, '\0');
        if (FAILED(infoQueue_->GetMessage(
                i, reinterpret_cast<D3D12_MESSAGE*>(buffer.data()), &size)) || size < sizeof(D3D12_MESSAGE)) {
            ++unreadable;
            continue;
        }
        const auto* msg = reinterpret_cast<const D3D12_MESSAGE*>(buffer.data());
        if (!msg) continue;
        // ERROR/CORRUPTION 恒落；WARNING 仅 init drain 落（见上）；INFO 只
        // 计数不打全文（防刷屏）。全部仍入存储（供设备丢失尾部诊断读）。
        if (msg->Severity == D3D12_MESSAGE_SEVERITY_INFO) {
            ++infoCount;
            continue;
        }
        // Dedicated captures keep one example of every warning ID in addition
        // to exact occurrence counts. Avoid per-frame repeats in long captures.
        bool firstWarning = false;
        if (P1ChecksInfoQueue()) {
            if (msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING) {
                ++infoQueueWarnings_;
                const u32 id = static_cast<u32>(msg->ID);
                auto& counts = infoQueueWarningCounts_;
                auto it = std::find_if(counts.begin(), counts.end(),
                    [id](const auto& item) { return item.first == id; });
                if (it == counts.end()) {
                    counts.emplace_back(id, u64{1});
                    firstWarning = true;
                } else {
                    ++it->second;
                }
            } else ++infoQueueErrors_; // retain existing conservative classification
        }
        if (msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING && !verboseInit && !firstWarning) {
            continue;
        }
        // 截断超长：按 NUL 实长（DescriptionByteLength 含结尾 NUL）取
        // min(实长, 上限)，截断时标注。
        size_t len = 0;
        if (msg->pDescription) {
            const void* nul = std::memchr(msg->pDescription, '\0', msg->DescriptionByteLength);
            len = nul ? static_cast<size_t>(static_cast<const char*>(nul) - msg->pDescription)
                      : msg->DescriptionByteLength;
        }
        const bool truncated = len > kInfoQueueTextLimit;
        const size_t emitLen = truncated ? kInfoQueueTextLimit : len;
        const bool isWarning = msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING;
        const char* severityLabel =
            isWarning ? "WARNING"
                      : (msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                             ? "CORRUPTION" : "ERROR");
        // WARNING 走 Warn 级（仅 init drain 到达此处）；ERROR/CORRUPTION 维持
        // Error 级。级别 token 需编译期常量（kLevel##level），故分支两份同构。
        if (isWarning) {
            PRIMAL_LOG_STREAM(Warn, "RHI.D3D12")
                << "[D3D12:validation] " << (context ? context : "")
                << " id=" << static_cast<unsigned long>(msg->ID)
                << " severity=" << severityLabel
                << ": " << std::string(msg->pDescription ? msg->pDescription : "", emitLen)
                << (truncated ? " ...(truncated)" : "") << std::endl;
        } else {
            PRIMAL_LOG_STREAM(Error, "RHI.D3D12")
                << "[D3D12:validation] " << (context ? context : "")
                << " id=" << static_cast<unsigned long>(msg->ID)
                << " severity=" << severityLabel
                << ": " << std::string(msg->pDescription ? msg->pDescription : "", emitLen)
                << (truncated ? " ...(truncated)" : "") << std::endl;
        }
        // 崩溃不丢：两条日志路径（ConsoleSink/无发射器回退）均为
        // fprintf(stderr)（stderr 无缓冲），此处显式 flush 再兜底一次——
        // 若下一条层内 AV 先于下一 drain 点发生，本行必已在盘上。
        std::fflush(stderr);
    }
    // init drain 的 INFO 摘要（计数即可，不打全文防刷屏）。
    if (verboseInit && infoCount > 0) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12:validation] " << (context ? context : "")
            << " " << infoCount << " INFO messages stored (full text skipped)"
            << std::endl;
    }
    // 两种"没落盘"分开归因（差分防重复报告；两 getter 均为 InfoQueue 生命
    // 周期累计值，ClearStoredMessages 不清零，取基线差分 = 自上轮 drain 以来）：
    // ① storage filter 拒收——消息根本没进存储（当前空 allow-all 过滤下正常
    //    恒 0；非 0 = 过滤器被改动/失效）。被拒的可能含 ERROR——保留可见性。
    // ② 消息总数上限挤出——进了队列但被新消息挤掉，内容永不可见
    //    （d3d12-blackfix：原文案把 ① 的 getter 误标成 "limit 512" 归因）。
    const u64 denied = infoQueue_->GetNumMessagesDeniedByStorageFilter();
    const bool newlyDenied = denied != infoQueueLastDenied_;
    if (newlyDenied) {
        PRIMAL_LOG_STREAM(Warn, "RHI.D3D12")
            << "[D3D12:validation] " << (context ? context : "")
            << " storage filter denied " << (denied >= infoQueueLastDenied_ ? denied - infoQueueLastDenied_ : denied)
            << " messages since last drain (never stored)" << std::endl;
        infoQueueLastDenied_ = denied;
    }
    const u64 discarded = infoQueue_->GetNumMessagesDiscardedByMessageCountLimit();
    if (P1ChecksInfoQueue()) {
        ++infoQueueChecks_;
        infoQueueUnreadable_ += unreadable;
    }
    if (P1ChecksInfoQueue() && (unreadable || newlyDenied || discarded || denied != infoQueueInitialDenied_)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] P1 InfoQueue validation failed at " << context
            << " denied=" << denied << " discarded=" << discarded << " unreadable=" << unreadable;
    }
    if (discarded > infoQueueLastDiscarded_) {
        PRIMAL_LOG_STREAM(Warn, "RHI.D3D12")
            << "[D3D12:validation] " << (context ? context : "")
            << " message count limit dropped " << (discarded - infoQueueLastDiscarded_)
            << " messages since last drain (queue limit " << kInfoQueueMessageLimit
            << " — oldest messages lost)" << std::endl;
    }
    infoQueueLastDiscarded_ = discarded;
    infoQueue_->ClearStoredMessages();
}

bool D3D12Device::createAllocator() {
    // F0-4（M0 批次 B 接线）: D3D12MemAlloc v3.0.1。
    D3D12MA::ALLOCATOR_DESC allocDesc{};
    // [R6/Windows] MSVC C2440：宏展开为 enum|enum（提升 int），int→enum
    // 无隐式转换（D3D12MA v3.0.1 的 ALLOCATOR_FLAGS 是普通未限定作用域 enum，
    // 头文件 L1060）。显式函数式转换收窄回枚举类型。
    allocDesc.Flags = D3D12MA::ALLOCATOR_FLAGS(D3D12MA_RECOMMENDED_ALLOCATOR_FLAGS);
    allocDesc.pDevice = device_.Get();
    allocDesc.pAdapter = adapter_.Get();  // AddRef 由 allocator 内部管理
    allocDesc.PreferredBlockSize = 0;     // 0 = 默认 64 MiB 块
    allocDesc.pAllocationCallbacks = nullptr;

    HRESULT hr = D3D12MA::CreateAllocator(&allocDesc, &d3d12maAllocator_);
    if (FAILED(hr) || !d3d12maAllocator_) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] D3D12MA::CreateAllocator failed hr=0x"
            << std::hex << static_cast<unsigned long>(hr) << std::dec << std::endl;
        d3d12maAllocator_ = nullptr;
        return false;  // fail-fast：allocator 是资源层前置，创建失败=初始化失败
    }
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 5.1 allocator created" << std::endl;
    return true;
}

bool D3D12Device::createResourceSubsystems() {
    // R10-B（对齐 VulkanDevice.cpp "Per-type free_list 预留" 与
    // MetalDevice.cpp Allocators reserved 惯例，此前 D3D12 独缺）：
    // RHIAllocator 底层 utl::vector 扩容（1.5x reserve）会整体搬迁既有
    // 槽位。CommandBufferManager 与 RenderSystem::cmdBuffers_ 缓存的是
    // 创建期 Get() 返回的池内裸指针——池从 0 容量起步时，第 2 个命令缓冲
    // 的分配（cap 1→3）即令第 1 个缓冲的缓存指针悬垂，Shutdown 期
    // cmdBuffers_[0]->Destroy() 对已 free 内存做虚调用 → 0xC0000005
    //（r8/r9 init 失败路径实测；Metal=256/Vulkan=32 预留故两端无此患）。
    // 初始化期一次性预留，运行期槽位高水位不超预留值即不再扩容搬移。
    // 数值逐池镜像 VulkanDevice（同一 harness 工作负载实测足够）；
    // pipeline 池预留另防 D3D12CommandBufferImpl 绑定镜像
    // bound{Graphics,Compute}Pipeline_（非拥有 D3D12Pipeline*）在
    // bind→draw 之间因管线池扩容而悬垂的同族隐患。
    commandBufferAllocator_.Reserve(64);
    bufferAllocator_.Reserve(2048);
    textureAllocator_.Reserve(1024);
    shaderAllocator_.Reserve(512);
    samplerAllocator_.Reserve(128);
    descriptorSetLayoutAllocator_.Reserve(256);
    pipelineLayoutAllocator_.Reserve(256);
    descriptorSetAllocator_.Reserve(2048);
    pipelineAllocator_.Reserve(512);
    syncAllocator_.Reserve(128);

    descriptorFailure_ = false;
    descriptorHeaps_.stableTables_ = EnvFlag("PRIMAL_P1_D3D12_STABLE_TABLES");
    if (!descriptorHeaps_.Initialize(device_.Get(),
                                     d3d12::D3D12DescriptorHeapManager::Config{})) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] descriptor heaps init failed" << std::endl;
        return false;
    }
    uploadRing_.Initialize(this);
    // R13/T2：mip gen 根签名（失败不 fatal——GenerateMipmaps 按调用量降级
    // 为 NOT-IMPLEMENTED Error；其余设备功能不受影响）。
    if (!mipGenerator_.Initialize(device_.Get())) {
        PRIMAL_LOG_STREAM(Warn, "RHI")
            << "[D3D12Device] mip generator root signature init failed — "
               "GenerateMipmaps will degrade to NOT-IMPLEMENTED" << std::endl;
    }
    PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[D3D12:init] stage 6.1 descriptor heaps + upload ring ready" << std::endl;
    return true;
}

bool D3D12Device::IsDeviceRemoved() const {
    // R12-E：const 语义下的活性查询（GetDeviceRemovedReason 幂等只读）。
    // device_ 为空（未初始化/已 Shutdown）按"未移除"返回——调用方
    // （关机序列）只在设备存在时关心该状态。
    if (!device_) return false;
    return device_->GetDeviceRemovedReason() != S_OK;
}

void D3D12Device::reportDeviceRemoval(HRESULT reason) {
    // M7 杂项修复：原字符串 "hr=0x" 配十进制值（格式误导）；改十进制直书。
    std::string message = "[D3D12Device] device removed: hr="
        + std::to_string(static_cast<unsigned long>(reason));
    switch (reason) {
        case DXGI_ERROR_DEVICE_HUNG: message += " (DEVICE_HUNG)"; break;
        case DXGI_ERROR_DEVICE_REMOVED: message += " (DEVICE_REMOVED)"; break;
        case DXGI_ERROR_DEVICE_RESET: message += " (DEVICE_RESET)"; break;
        case DXGI_ERROR_DRIVER_INTERNAL_ERROR: message += " (DRIVER_INTERNAL_ERROR)"; break;
        case DXGI_ERROR_INVALID_CALL: message += " (INVALID_CALL)"; break;
        default: break;
    }
    // InfoQueue 尾部消息：丢失瞬间的驱动侧诊断。
    // R17：8 → 64。run 43876024964 实测移除窗口内多类误用并发（SRV 维度
    // 溢出 + UAV 无标志目标），8 条尾部截断会丢前面的现场；容量已抬到
    // 65536（d3d12-blackfix），64 条 drain 无溢出风险。
    if (infoQueue_) {
        const u64 count = infoQueue_->GetNumStoredMessages();
        const u64 tail = count > 64 ? count - 64 : 0;  // 最多 64 条
        for (u64 i = tail; i < count; ++i) {
            SIZE_T size = 0;
            if (FAILED(infoQueue_->GetMessage(i, nullptr, &size)) || size == 0) continue;
            std::string buffer(size, '\0');
            if (FAILED(infoQueue_->GetMessage(
                    i, reinterpret_cast<D3D12_MESSAGE*>(buffer.data()), &size))) {
                continue;
            }
            const auto* msg = reinterpret_cast<const D3D12_MESSAGE*>(buffer.data());
            message += "\n  [InfoQueue] ";
            message.append(msg->pDescription ? msg->pDescription : "",
                           msg->pDescription ? msg->DescriptionByteLength : 0);
        }
    }
    fencePool_.OnDeviceRemoved();
    PRIMAL_LOG_STREAM(Error, "RHI") << message << std::endl;
}

// ============================================================================
// 生命周期 / 帧循环
// ============================================================================

void d3d12::twin_audit::Publish() {
    if (auto* trace = d3d12::twin_audit::Active()) {
        trace->ReportPage([](const std::string& row) {
            PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[P1PageCS] " << row << std::endl;
        });
        trace->Report([](const std::string& row) {
            PRIMAL_LOG_STREAM(Info, "RHI.D3D12") << "[P1Twin] " << row << std::endl;
        });
    }
}

void D3D12Device::shutdownImpl() {
    // 等 GPU 全安静再释放（fence 目标值语义，无帧数算术）。
    if (device_ && graphicsQueue_ && fencePool_.GetCompletedValue() != UINT64_MAX) {
        const u64 target = fencePool_.NextTarget();
        if (fencePool_.Signal(graphicsQueue_.Get(), target)) {
            if (!fencePool_.Wait(target, 5000)) {
                // R8 埋点：关闭期 fence 等待有限超时（5s）可见化。
                PRIMAL_LOG_STREAM(Warn, "RHI.D3D12")
                    << "[D3D12:shutdown] final fence wait TIMEOUT (5000ms, target="
                    << target << ")" << std::endl;
            }
        }
    }

    // M1 资源层子系统：逆初始化序（先停上传/mip 资产，再整队释放资源池并排干 GC
    // 让 D3D12Texture/D3D12Sampler 的描述符槽位回调在 descriptorHeaps_ 存活期内完成，
    // 最后释放 descriptorHeaps_ 与 D3D12MA allocator）。
    uploadRing_.Shutdown();
    mipGenerator_.Shutdown();

    // 各类型分配器整队释放（触发资源析构 → GC 延迟入队），随后强制排干
    // （基类 gc_.Shutdown 在本函数之前已跑过一次 Flush；析构期间新入队的
    // 延迟项在此显式收尾——WaitIdle 已保证 GPU 静止，立即执行安全）。
    bufferAllocator_.Shutdown();
    textureAllocator_.Shutdown();
    shaderAllocator_.Shutdown();
    pipelineAllocator_.Shutdown();
    samplerAllocator_.Shutdown();
    descriptorSetLayoutAllocator_.Shutdown();
    pipelineLayoutAllocator_.Shutdown();
    descriptorSetAllocator_.Shutdown();
    commandBufferAllocator_.Shutdown();
    syncAllocator_.Shutdown();
    queryPoolAllocator_.Shutdown();
    renderPasses_.clear();
    stateTracker_ = d3d12::D3D12StateTracker{};
    gc_.Flush();
    d3d12::twin_audit::Publish();
    descriptorHeaps_.Shutdown();

    // F0-4: D3D12MA allocator 释放（Release，与 createAllocator 严格成对）。
    // 先于 device_.Reset()——allocator 持有 device/adapter 引用。
    if (d3d12maAllocator_) {
        d3d12maAllocator_->Release();
        d3d12maAllocator_ = nullptr;
    }
    // Debug 对象泄漏报告：release 本体前先摘除设备引用。
    if (device_ && infoQueue_) {
        FinishValidationObservation();
        infoQueue_.Reset();
    }
    if (device_) {
        ComPtr<ID3D12DebugDevice> debugDevice;
        if (SUCCEEDED(device_.As(&debugDevice))) debugDevice->ReportLiveDeviceObjects(
            D3D12_RLDO_SUMMARY | D3D12_RLDO_IGNORE_INTERNAL);
    }
    fencePool_.Shutdown();
    graphicsQueue_.Reset();
    device_.Reset();
    adapter_.Reset();
    dxgiFactory_.Reset();
    debugController_.Reset();
    warp_ = false;
}

void D3D12Device::waitIdleImpl() const { (void)WaitIdleConfirmed(); }

bool D3D12Device::WaitIdleConfirmed() const {
    // const 语义下的等待：fence 目标值递增 + CPU 事件等待。
    auto* self = const_cast<D3D12Device*>(this);
    if (!device_ || !graphicsQueue_) return false;
    const HRESULT reason = device_->GetDeviceRemovedReason();
    if (reason != S_OK) {
        self->reportDeviceRemoval(reason);
        return false;
    }
    const u64 target = self->fencePool_.NextTarget();
    if (self->fencePool_.Signal(graphicsQueue_.Get(), target)) {
        if (!self->fencePool_.Wait(target, 10000)) {
            // R8 埋点：有限超时（10s）返回 false 而非挂起——日志可见即证
            // "超时"类症状不在此路径的无限等待（区分挂起点用）。
            PRIMAL_LOG_STREAM(Warn, "RHI.D3D12")
                << "[D3D12:init/wait] waitIdle fence wait TIMEOUT (10000ms, target="
                << target << ")" << std::endl;
            return false;
        }
        return device_->GetDeviceRemovedReason() == S_OK;
    }
    return false;
}

bool D3D12Device::TryBeginFrame() {
    if (!IsValid()) return false;
    // Submit records both guards on the DIRECT queue's fence. Do not
    // advance the GC, descriptor epochs or upload offset until both pass.
    return TryBeginGuardedFrame(frameCount_, desc_.maxFramesInFlight,
        [this](u32 slot) { return descriptorHeaps_.FrameGuard(slot); },
        uploadRing_.NextFrameGuard(),
        [this](u64 target) {
            if (fencePool_.Wait(target, 10000)) return true;
            PRIMAL_LOG_STREAM(Error, "RHI.D3D12")
                << "[D3D12Device] frame reuse unconfirmed (target=" << target
                << ", completed=" << fencePool_.GetCompletedValue() << ")" << std::endl;
            return false;
        },
        [this] { RHIDevice<D3D12Device>::BeginFrame(); });
}

void D3D12Device::beginFrameImpl() {
    // R21-D：帧首 drain——上一帧提交后/完成期到达的验证消息先落盘。
    DrainInfoQueueMessages("beginFrame");
    currentFrameIndex_ = static_cast<u32>(frameCount_ % desc_.maxFramesInFlight);
    // 帧槽推进：staging 环 + 描述符槽轮转（复用判定 = fence 完成值）。
    uploadRing_.AdvanceAfterWait();
    descriptorHeaps_.AdvanceAfterWait(currentFrameIndex_, fencePool_);
    // R22-S1：首个 BeginFrame = init 期结算点（宿主资源加载在帧循环之前
    // 完成——此处的唯一 sampler 内容数/高水位即 init 阶段总账）。无
    // BeginFrame 宿主（M 系列测试 harness 形态）不经过本行，init 证据
    // 由逐新内容日志 + Shutdown 统计补齐（见 LogSamplerSharingStats）。
    if (!loggedInitSamplerStats_) {
        loggedInitSamplerStats_ = true;
        descriptorHeaps_.LogSamplerSharingStats("first beginFrame (init phase)");
    }
    // R21-C：帧序号推进 + 逐帧埋点（详情行在 DescriptorHeaps::BeginFrame）。
    ++frameTraceBeginFrameSeq_;
    if (FrameTraceEnabled()) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12FrameTrace] beginFrame: frameCount=" << frameCount_
            << " frameIndex=" << currentFrameIndex_
            << " submitSeq=" << frameTraceSubmitSeq_ << std::endl;
    }
}

void D3D12Device::endFrameImpl() {
    // 提交边界状态衰减（buffer 全衰减；提升态纹理衰减——D3D12 提交边界
    // 隐式行为，tracker 建模之）。衰减记录（信息性）在此丢弃。
    // 注：Submit 时点也已推进；此处兜底非 RenderSystem 宿主的裸录制路径。
    (void)stateTracker_.OnSubmitBoundary();
    // GC 推进由 CRTP 基类 EndFrame 完成（kGcOffset=3 对齐 MAX_FRAMES_IN_FLIGHT）。
}

void D3D12Device::presentImpl() {
    // Present 由 RenderSystem 经 RHISwapChain::Present 驱动（Vulkan 同构）；
    // 设备层无动作。
}

void D3D12Device::queryDeviceInfo(DeviceInfo& info) {
    info.platform = RHIPlatform::D3D12;
    info.maxRenderTargets = 8;
    info.adapterKind = warp_ ? AdapterKind::Software : AdapterKind::Unknown;
    if (adapter_) {
        DXGI_ADAPTER_DESC3 desc3{};
        if (SUCCEEDED(adapter_->GetDesc3(&desc3))) {
            if (warp_ || (desc3.Flags & DXGI_ADAPTER_FLAG3_SOFTWARE)) {
                info.adapterKind = AdapterKind::Software;
            } else if (!(desc3.Flags & DXGI_ADAPTER_FLAG3_REMOTE)) {
                info.adapterKind = AdapterKind::Hardware;
            }
            // WCHAR -> char（设备名 ASCII 化；非 ASCII 截断为 '?'，诊断用途足够）
            for (u32 i = 0; i < 255 && desc3.Description[i]; ++i) {
                info.deviceName[i] = static_cast<char>(
                    desc3.Description[i] < 128 ? desc3.Description[i] : L'?');
            }
            info.dedicatedVideoMemory = desc3.DedicatedVideoMemory;
            info.sharedSystemMemory = desc3.SharedSystemMemory;
        }
    }
    if (device_) {
        D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT va{};
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 options5{};
        // 能力位按 Master Plan 功能面逐步填充；M0 仅记录 raytracing/mesh。
        // [R6/Windows] 真名核对（官方 DirectX-Headers d3d12.h）：OPTIONS7 字段
        // 是 MeshShaderTier（L3182），枚举是 D3D12_MESH_SHADER_TIER（L3166，
        // D3D12_MESH_SHADER_TIER_NOT_SUPPORTED=0 / _TIER_1=10）——
        // MeshShaderPipelineTier / D3D12_MESH_SHADER_PIPELINE_TIER_* 均不存在。
        D3D12_FEATURE_DATA_D3D12_OPTIONS7 options7{};
        if (SUCCEEDED(device_->CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7, &options7, sizeof(options7)))) {
            info.supportsMeshShaders = options7.MeshShaderTier
                != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
        }
        (void)va; (void)options5;
    }
}

u32 D3D12Device::getCurrentFrameIndexImpl() const { return currentFrameIndex_; }

// ============================================================================
// M5 F5-2：indirect command signature（惰性创建）
// ============================================================================

ID3D12CommandSignature* D3D12Device::GetDrawIndirectSignature() {
    if (drawIndirectSignature_) return drawIndirectSignature_.Get();
    // 布局=VkDrawIndirectCommand 4×u32（vertexCount/instanceCount/firstVertex/
    // firstInstance）≡ D3D12_DRAW_ARGUMENTS 字段序（VertexCountPerInstance/
    // InstanceCount/StartVertexLocation/StartInstanceLocation）——字节级一致。
    D3D12_INDIRECT_ARGUMENT_DESC arg{};
    arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
    D3D12_COMMAND_SIGNATURE_DESC desc{};
    desc.ByteStride = kIndirectDrawArgStride;  // 16
    desc.NumArgumentDescs = 1;
    desc.pArgumentDescs = &arg;
    if (FAILED(device_->CreateCommandSignature(&desc, nullptr,
                                               IID_PPV_ARGS(&drawIndirectSignature_)))) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] CreateCommandSignature(DRAW) failed" << std::endl;
        return nullptr;
    }
    return drawIndirectSignature_.Get();
}

ID3D12CommandSignature* D3D12Device::GetDrawIndexedIndirectSignature() {
    if (drawIndexedIndirectSignature_) return drawIndexedIndirectSignature_.Get();
    // 布局=VkDrawIndexedIndirectCommand 5×u32 = 20B（indexCount/instanceCount/
    // firstIndex/vertexOffset/firstInstance）≡ D3D12_DRAW_INDEXED_ARGUMENTS
    // 字段序（IndexCountPerInstance/InstanceCount/StartIndexLocation/
    // BaseVertexLocation/StartInstanceLocation）——字节级一致，零翻译。
    D3D12_INDIRECT_ARGUMENT_DESC arg{};
    arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
    D3D12_COMMAND_SIGNATURE_DESC desc{};
    desc.ByteStride = kIndirectDrawIndexedArgStride;  // 20
    desc.NumArgumentDescs = 1;
    desc.pArgumentDescs = &arg;
    if (FAILED(device_->CreateCommandSignature(&desc, nullptr,
                                               IID_PPV_ARGS(&drawIndexedIndirectSignature_)))) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] CreateCommandSignature(DRAW_INDEXED) failed" << std::endl;
        return nullptr;
    }
    return drawIndexedIndirectSignature_.Get();
}

// [R6/Windows] M5 只交付了 DRAW/DRAW_INDEXED 两个签名；DispatchIndirect 误写为
// 不存在的 ID3D12GraphicsCommandList::DispatchIndirect（MSVC C2039）。compute
// indirect 的正规形态 = DISPATCH 类型 CommandSignature + ExecuteIndirect。
// 布局=VkDispatchIndirectCommand 3×u32(x,y,z)=12B ≡ D3D12_DISPATCH_ARGUMENTS
// 字段序（ThreadGroupCountX/Y/Z）——字节级一致，零翻译。
ID3D12CommandSignature* D3D12Device::GetDispatchIndirectSignature() {
    if (dispatchIndirectSignature_) return dispatchIndirectSignature_.Get();
    D3D12_INDIRECT_ARGUMENT_DESC arg{};
    arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    D3D12_COMMAND_SIGNATURE_DESC desc{};
    desc.ByteStride = kIndirectDispatchArgStride;  // 12
    desc.NumArgumentDescs = 1;
    desc.pArgumentDescs = &arg;
    if (FAILED(device_->CreateCommandSignature(&desc, nullptr,
                                               IID_PPV_ARGS(&dispatchIndirectSignature_)))) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] CreateCommandSignature(DISPATCH) failed" << std::endl;
        return nullptr;
    }
    return dispatchIndirectSignature_.Get();
}
double D3D12Device::getTimestampPeriodImpl() const { return timestampPeriodNs_; }

// ============================================================================
// Per-type lookup
// ============================================================================

// Texture handles carry the allocator generation. Buffers use the raw pool index.
// InsertBarrier receives a single ResourceHandle and must resolve exactly one type.
d3d12::D3D12Texture* D3D12Device::GetTexture(ResourceHandle handle) {
    if (handle == handles::INVALID_RESOURCE || (handle >> 32) == 0) return nullptr;
    return textureAllocator_.GetChecked(handle);
}
d3d12::D3D12Buffer* D3D12Device::GetBuffer(ResourceHandle handle) {
    if ((handle >> 32) != 0) return nullptr;
    return bufferAllocator_.Get(static_cast<u32>(handle));
}
d3d12::D3D12Shader* D3D12Device::GetShader(ShaderHandle handle) {
    if (handle == handles::INVALID_SHADER) return nullptr;
    return shaderAllocator_.Get(static_cast<u32>(handle));
}
d3d12::D3D12Pipeline* D3D12Device::GetPipeline(PipelineHandle handle) {
    if (handle == handles::INVALID_PIPELINE) return nullptr;
    return pipelineAllocator_.Get(static_cast<u32>(handle));
}
d3d12::D3D12PipelineLayout* D3D12Device::GetPipelineLayout(PipelineLayoutHandle handle) {
    if (handle == handles::INVALID_PIPELINE_LAYOUT) return nullptr;
    return pipelineLayoutAllocator_.Get(static_cast<u32>(handle));
}
d3d12::D3D12DescriptorSetLayout* D3D12Device::GetDescriptorSetLayout(
    DescriptorSetLayoutHandle handle) {
    if (handle == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return nullptr;
    return descriptorSetLayoutAllocator_.Get(static_cast<u32>(handle));
}
d3d12::D3D12DescriptorSet* D3D12Device::GetDescriptorSet(DescriptorSetHandle handle) {
    if (handle == handles::INVALID_DESCRIPTOR_SET) return nullptr;
    return descriptorSetAllocator_.Get(static_cast<u32>(handle));
}
d3d12::D3D12Sampler* D3D12Device::GetSampler(SamplerHandle handle) {
    if (handle == handles::INVALID_SAMPLER) return nullptr;
    return samplerAllocator_.Get(static_cast<u32>(handle));
}
d3d12::D3D12CommandBufferImpl* D3D12Device::GetCommandBuffer(CommandBufferHandle handle) {
    if (handle == handles::INVALID_COMMAND_BUFFER) return nullptr;
    return commandBufferAllocator_.Get(static_cast<u32>(handle));
}
d3d12::D3D12SyncObject* D3D12Device::GetSync(SyncHandle handle) {
    if (handle == handles::INVALID_SYNC) return nullptr;
    return syncAllocator_.Get(static_cast<u32>(handle));
}
const RenderPassDesc* D3D12Device::GetRenderPassDesc(RenderPassHandle handle) const {
    for (const auto& [h, desc] : renderPasses_) {
        if (h == handle) return &desc;
    }
    return nullptr;
}

// ============================================================================
// F0-11 公共契约：诊断查询（M1 接通）
// ============================================================================

bool D3D12Device::GetTextureSize(ResourceHandle texture, u32& width, u32& height) {
    d3d12::D3D12Texture* tex = GetTexture(texture);
    if (!tex) return false;
    width = tex->GetTextureDesc().size.x;
    height = tex->GetTextureDesc().size.y;
    return true;
}

u32 D3D12Device::GetTextureCopyMipCount(ResourceHandle texture) {
    auto* tex = GetTexture(texture);
    // BlitTexture addresses the native resource starting at mip zero.
    if (!tex || tex->viewMode_ || tex->GetTextureDesc().type != TextureType::Texture2D) return 0;
    return tex->GetTextureDesc().mipLevels;
}

DataFormat D3D12Device::GetTextureFormat(ResourceHandle texture) {
    d3d12::D3D12Texture* tex = GetTexture(texture);
    return tex ? tex->GetTextureDesc().format : DataFormat::Unknown;
}

bool D3D12Device::SupportsTexture3DLinearFiltering(DataFormat format) const {
    if (!device_ || format == DataFormat::Unknown) return false;
    const u32 dxgi = d3d12::ToDxgiFormat(format);
    if (dxgi == d3d12::kDXGIFormat_Unknown) return false;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{};
    support.Format = static_cast<DXGI_FORMAT>(dxgi);
    if (FAILED(device_->CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support)))) {
        return false;
    }
    constexpr D3D12_FORMAT_SUPPORT1 kRequired =
        D3D12_FORMAT_SUPPORT1_TEXTURE3D | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
    return (support.Support1 & kRequired) == kRequired;
}

bool D3D12Device::SupportsTexture3DStorageFormat(DataFormat format) const {
    if (!device_ || format == DataFormat::Unknown) return false;
    const u32 dxgi = d3d12::ToDxgiFormat(format);
    if (dxgi == d3d12::kDXGIFormat_Unknown) return false;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{};
    support.Format = static_cast<DXGI_FORMAT>(dxgi);
    if (FAILED(device_->CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support)))) {
        return false;
    }
    constexpr D3D12_FORMAT_SUPPORT1 kReq1 =
        D3D12_FORMAT_SUPPORT1_TEXTURE3D |
        D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE |
        D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
    constexpr D3D12_FORMAT_SUPPORT2 kReq2 =
        D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD |
        D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
    return (support.Support1 & kReq1) == kReq1 && (support.Support2 & kReq2) == kReq2;
}

bool D3D12Device::GetBufferByteSize(ResourceHandle buffer, u64& bytes) {
    d3d12::D3D12Buffer* buf = GetBuffer(buffer);
    if (!buf) { bytes = 0; return false; }
    bytes = buf->GetBufferDesc().size;
    return true;
}

// ============================================================================
// F1-1 交换链
// ============================================================================

RHISwapChain* D3D12Device::createSwapChainImpl(const SwapChainDesc& desc) {
    auto* sc = new d3d12::D3D12SwapChain(*this, desc);
    if (!sc->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] D3D12SwapChain::Initialize failed" << std::endl;
        delete sc;
        return nullptr;
    }
    return sc;
}

void D3D12Device::destroySwapChainImpl(RHISwapChain* swapChain) {
    // backbuffer wrap 纹理由 D3D12SwapChain::Destroy 先行释放（销毁顺序
    // 契约：wrap 先于 IDXGISwapChain）。
    delete swapChain;
}

ResourceHandle D3D12Device::WrapSwapChainBuffer(RHISwapChain& /*owner*/,
                                               const TextureDesc& desc,
                                               ID3D12Resource* buffer) {
    // R21-C 埋点：backbuffer wrap 重建 = swapchain Resize/创建路径事件
    //（ResizeBuffers → destroyBackBuffers+createBackBuffers）——resize 事件
    // 帧号与黑帧对齐（submitSeq 为设备侧帧代理；宿主不驱动 BeginFrame 时
    // 无 frameCount 可用）。
    if (FrameTraceEnabled()) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12FrameTrace] backbuffer wrap: id-new submitSeq="
            << frameTraceSubmitSeq_ << " frameCount=" << frameCount_
            << " (" << desc.size.x << "x" << desc.size.y << ")" << std::endl;
    }
    const u32 id = textureAllocator_.Allocate(*this, desc, buffer);
    d3d12::D3D12Texture* tex = textureAllocator_.Get(id);
    if (!tex || !tex->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] backbuffer wrap init failed" << std::endl;
        textureAllocator_.Free(id);
        return handles::INVALID_RESOURCE;
    }
    // tracker 注册：Present 初始态（D3D12 位值 = COMMON；渲染前经
    // BeginRenderPass 显式转 RENDER_TARGET）。R16-A：注册失败显式告警
    // （仅同 (id,texture) 双注册会失败——同号 buffer 共存自 R16-A 起合法）。
    const ResourceHandle handle = textureAllocator_.MakeHandle(id);
    tex->SetHandle(handle);
    if (!stateTracker_.RegisterResource(handle, true, desc.mipLevels,
                                         desc.arraySize, 1, ResourceState::Present)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] tracker register rejected (double-register) "
               "backbuffer wrap id=" << id << std::endl;
    }
    return handle;
}

void D3D12Device::UnwrapSwapChainBuffer(ResourceHandle handle) {
    if (!GetTexture(handle)) return;
    if (FrameTraceEnabled()) {  // R21-C：同 WrapSwapChainBuffer（resize 事件侧）
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12FrameTrace] backbuffer unwrap: id=" << u32(handle)
            << " submitSeq=" << frameTraceSubmitSeq_
            << " frameCount=" << frameCount_ << std::endl;
    }
    // R16-A：注销按 (id, isTexture=true)——不波及同号 buffer 条目。
    stateTracker_.UnregisterResource(handle, true);
    textureAllocator_.Free(static_cast<u32>(handle));
}

// ============================================================================
// F1-3 Buffer / Texture
// ============================================================================

ResourceHandle D3D12Device::createBufferImpl(const BufferDesc& desc) {
    const u32 id = bufferAllocator_.Allocate(*this, desc);
    d3d12::D3D12Buffer* buffer = bufferAllocator_.Get(id);
    if (!buffer || !buffer->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] buffer create failed name='"
                                        << desc.name << "'" << std::endl;
        // R15：0x887a0005 类失败首现即查移除原因——init 期静默移除的现场
        // 证据（GPUDrivenDraw Global Buffers 三轮均在此首次暴露 removed，
        // 但原因从未落日志）。进程级一次性。
        static bool removalReasonLogged = false;
        if (!removalReasonLogged) {
            const HRESULT rr = device_->GetDeviceRemovedReason();
            if (rr != S_OK) {
                reportDeviceRemoval(rr);
                removalReasonLogged = true;
            }
        }
        bufferAllocator_.Free(id);
        return handles::INVALID_RESOURCE;
    }
    // M5 F5-2/F5-4：buffer 也进 StateTracker（D3D12Buffer.h 的 COMMON 提升
    // 注释仍成立——tracker 规则② COMMON→任意状态零 barrier 提升；注册后
    // UAV→INDIRECT_ARGUMENT 等 buffer 显式转换才能产出 op（F5-2 arg buffer
    // 状态流转，对齐 D3D12ExecuteIndirect 官方样例模式）。BufferDesc 无
    // initialState → 恒按 COMMON（General）注册。R16-A：注册失败显式告警
    //（仅同 (id,buffer) 双注册会失败；同号纹理共存自 R16-A 起合法——
    // bufferAllocator_/textureAllocator_ 两池各自从 0 编号，同号必然重叠）。
    if (!stateTracker_.RegisterResource(ResourceHandle(id), false, 1, 1, 1,
                                        ResourceState::General)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] tracker register rejected (double-register) "
               "buffer id=" << id << " name='" << desc.name << "'" << std::endl;
    }
    return ResourceHandle(id);
}

void D3D12Device::destroyBufferImpl(ResourceHandle handle) {
    if (handle == handles::INVALID_RESOURCE) return;
    if (!GetBuffer(handle)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] double-free buffer handle=" << handle << " — skipping" << std::endl;
        return;
    }
    if (descriptorHeaps_.stableTables_ && P1ChecksInfoQueue() && sourceReleaseTraceCount_ < 128) {
        ++sourceReleaseTraceCount_;
        const auto& desc = GetBuffer(handle)->GetBufferDesc();
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[P1SourceRelease] type=Buffer handle=" << bufferAllocator_.MakeHandle(static_cast<u32>(handle))
            << " size=" << desc.size << " name=" << desc.name << std::endl;
    }
    stateTracker_.UnregisterResource(handle, false);  // M5+R16-A：与纹理对称，按类型注销
    bufferAllocator_.Free(static_cast<u32>(handle));
}

void* D3D12Device::mapBufferImpl(ResourceHandle handle, u64 offset, u64 size) {
    d3d12::D3D12Buffer* buffer = GetBuffer(handle);
    // 与 VulkanDevice / DawnDevice 对齐：直调 mapImpl(offset, size)，
    // 避开 RHIResource::Map() 缓存首次 offset 的 mappedData_ 及基类析构副作用。
    return buffer ? buffer->mapImpl(offset, size) : nullptr;
}

void D3D12Device::unmapBufferImpl(ResourceHandle handle) {
    d3d12::D3D12Buffer* buffer = GetBuffer(handle);
    if (buffer) buffer->unmapImpl();
}

void D3D12Device::setBufferDirtySizeImpl(ResourceHandle /*handle*/, u64 /*size*/) {
    // 持久映射路径无需 dirty 通知（Vulkan/Metal 同为 no-op）。
}

ResourceHandle D3D12Device::createTextureImpl(const TextureDesc& desc) {
    const u32 id = textureAllocator_.Allocate(*this, desc);
    d3d12::D3D12Texture* texture = textureAllocator_.Get(id);
    if (!texture || !texture->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] texture create failed name='"
                                        << desc.name << "'" << std::endl;
        textureAllocator_.Free(id);
        return handles::INVALID_RESOURCE;
    }
    // tracker 注册（mip/array/plane 几何 + COMMON 初始态——写类使用须显式
    // transition；读类可从 COMMON 自动提升，见 D3D12StateTracker 文件头）。
    // M6 F6-3：TEXTURE3D 无数组维（D3D12 DepthOrArraySize=depth；子资源数
    // = mipLevels×1×plane）——arraySize 恒按 1 注册（防御误传 >1 时模型
    // 与 D3D12 实际子资源几何脱钩；单测 TestM6Texture3DSubresourceModel）。
    // R12-C：TextureCube 注册 6 面层——与 D3D12Texture::Initialize 的资源
    // 创建同口径（见其 R12-C 注释；Vulkan ici.arrayLayers=6 的镜像），
    // 否则 1..5 面的 Transition 因"未知 subresource"被 tracker 静默丢弃。
    d3d12::D3D12Texture* stored = textureAllocator_.Get(id);
    // R16-A：注册失败显式告警。这是 #538 根因链的静默点——M0 键空间下
    // 同号 buffer 先注册即令本注册被"双注册防御"拒绝且无人知晓，此后该
    // 纹理全部 Transition 返回空 op（无 barrier），GPU 态滞留 COMMON 直至
    // mipgen 首个写类状态被 debug-layer #538 拦下（Windows 十五测实证）。
    // 十六测若仍见本日志，属同 id 同纹理真双注册（生命周期 bug），不再是
    // 同号冲突。
    const u32 trackedArrayLayers =
        desc.type == TextureType::Texture3D ? 1u
        : desc.type == TextureType::TextureCube ? 6u
                                                : desc.arraySize;
    const ResourceHandle handle = textureAllocator_.MakeHandle(id);
    texture->SetHandle(handle);
    if (!stateTracker_.RegisterResource(handle, true, desc.mipLevels,
                                        trackedArrayLayers,
                                        stored->PlaneCount(),
                                        ResourceState::General)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] tracker register rejected (double-register) "
               "texture id=" << id << " name='" << desc.name << "'" << std::endl;
    }
    return handle;
}

bool D3D12Device::DestroyTextureAfterCompletion(ResourceHandle handle, u64 lastUseTicket,
                                                u64 completedTicket) {
    if (!lastUseTicket || completedTicket < lastUseTicket) return false;
    auto* texture = GetTexture(handle);
    if (!texture || !texture->GetTextureDesc().dedicatedAllocation ||
        (!texture->IsCommitted() && !texture->IsTiled())) return false;
    if (texture->IsTiled() && !texture->setTileMapping(false)) return false;
    // Release the completed resource and its dedicated allocation now.
    // Descriptor slots and state tracking still use the normal destruction path.
    texture->resource_.Reset();
    texture->allocation_->Release();
    texture->allocation_ = nullptr;
    destroyTextureImpl(handle);
    return true;
}

void D3D12Device::destroyTextureImpl(ResourceHandle handle) {
    if (handle == handles::INVALID_RESOURCE) return;
    if (!GetTexture(handle)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] double-free texture handle=" << handle << " — skipping" << std::endl;
        return;
    }
    if (descriptorHeaps_.stableTables_ && P1ChecksInfoQueue() && sourceReleaseTraceCount_ < 128) {
        ++sourceReleaseTraceCount_;
        const auto& desc = GetTexture(handle)->GetTextureDesc();
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[P1SourceRelease] type=Texture handle=" << handle
            << " size=" << desc.size.x << "x" << desc.size.y << " name=" << desc.name << std::endl;
    }
    stateTracker_.UnregisterResource(handle, true);  // R16-A：按 (id, texture) 注销
    textureAllocator_.Free(static_cast<u32>(handle));
}

ResourceHandle D3D12Device::createTextureViewImpl(const TextureViewDesc& desc) {
    d3d12::D3D12Texture* src = GetTexture(desc.texture);
    if (!src) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] texture view: src unresolved" << std::endl;
        return handles::INVALID_RESOURCE;
    }
    // Keep the native resource and descriptor across texture pool growth.
    d3d12::D3D12Texture alias(*this, desc, *src);
    const u32 id = textureAllocator_.Allocate(std::move(alias));
    d3d12::D3D12Texture* view = textureAllocator_.Get(id);
    if (!view || !view->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] texture view init failed" << std::endl;
        textureAllocator_.Free(id);
        return handles::INVALID_RESOURCE;
    }
    // view 不重复注册 tracker（状态与源纹理共享同一物理资源）。
    const ResourceHandle handle = textureAllocator_.MakeHandle(id);
    view->SetHandle(handle);
    return handle;
}

// ============================================================================
// F1-7 Shader（DXIL 承载；入口恒 main）
// ============================================================================

ShaderHandle D3D12Device::createShaderImpl(const void* data, size_t size, ShaderStage stage,
                                          const char* entryPoint) {
    const u32 id = shaderAllocator_.Allocate(*this, data, size, stage, entryPoint);
    d3d12::D3D12Shader* shader = shaderAllocator_.Get(id);
    if (!shader || !shader->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] shader create failed (DXIL validate)" << std::endl;
        shaderAllocator_.Free(id);
        return handles::INVALID_SHADER;
    }
    shader->SetHandle(ShaderHandle(id));
    return ShaderHandle(id);
}

void D3D12Device::destroyShaderImpl(ShaderHandle handle) {
    if (handle == handles::INVALID_SHADER) return;
    // r9 幂等防护：与 buffer/texture 同款 double-free 守卫。Free() 落到
    // 已释放槽位时 free_list::remove 会二次跑 ~T()（Release 下 assert 死、
    // 0xCC 毒化槽上 vptr 已被空闲链戳覆盖）——虚调用跳野地址即 0xC0000005
    // （r9 Shutdown AV 根因族）。合法单次销毁不受影响。
    if (!GetShader(handle)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] double-free shader handle=" << handle << " — skipping" << std::endl;
        return;
    }
    shaderAllocator_.Free(static_cast<u32>(handle));
}

// ============================================================================
// F1-4 Pipeline / PipelineLayout
// ============================================================================

PipelineHandle D3D12Device::createGraphicsPipelineImpl(const GraphicsPipelineDesc& desc) {
    const u32 id = pipelineAllocator_.Allocate(*this);
    d3d12::D3D12Pipeline* pipeline = pipelineAllocator_.Get(id);
    if (!pipeline || !pipeline->InitializeGraphics(desc)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] graphics pipeline create failed" << std::endl;
        pipelineAllocator_.Free(id);
        return handles::INVALID_PIPELINE;
    }
    pipeline->SetHandle(PipelineHandle(id));
    return PipelineHandle(id);
}

PipelineHandle D3D12Device::createComputePipelineImpl(const ComputePipelineDesc& desc) {
    const u32 id = pipelineAllocator_.Allocate(*this);
    d3d12::D3D12Pipeline* pipeline = pipelineAllocator_.Get(id);
    if (!pipeline || !pipeline->InitializeCompute(desc)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] compute pipeline create failed" << std::endl;
        pipelineAllocator_.Free(id);
        return handles::INVALID_PIPELINE;
    }
    pipeline->SetHandle(PipelineHandle(id));
    return PipelineHandle(id);
}

void D3D12Device::destroyPipelineImpl(PipelineHandle handle) {
    if (handle == handles::INVALID_PIPELINE) return;
    // r9 幂等防护：同 buffer/texture 守卫（Free 落已释放槽位会二次 ~T()，
    // 毒化 vptr 上虚调用 → AV；见 destroyShaderImpl 注）。
    d3d12::D3D12Pipeline* p = GetPipeline(handle);
    if (!p) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] double-free pipeline handle=" << handle << " — skipping" << std::endl;
        return;
    }
    p->Destroy();
    pipelineAllocator_.Free(static_cast<u32>(handle));
}

// ============================================================================
// RenderPass（desc 存储；BeginRenderPass(handle) 重放）
// ============================================================================

RenderPassHandle D3D12Device::createRenderPassImpl(const RenderPassDesc& desc) {
    const RenderPassHandle handle = RenderPassHandle(nextRenderPassHandle_++);
    renderPasses_.emplace_back(handle, desc);
    return handle;
}

void D3D12Device::destroyRenderPassImpl(RenderPassHandle handle) {
    for (auto it = renderPasses_.begin(); it != renderPasses_.end(); ++it) {
        if (it->first == handle) {
            renderPasses_.erase(it);
            return;
        }
    }
}

// ============================================================================
// F1-6 CommandBuffer / Submit
// ============================================================================

CommandBufferHandle D3D12Device::createCommandBufferImpl(CommandQueueType type) {
    const u32 id = commandBufferAllocator_.Allocate(*this, type);
    d3d12::D3D12CommandBufferImpl* cmd = commandBufferAllocator_.Get(id);
    if (!cmd || !cmd->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] command buffer create failed" << std::endl;
        commandBufferAllocator_.Free(id);
        return handles::INVALID_COMMAND_BUFFER;
    }
    cmd->SetHandle(CommandBufferHandle(id));
    RegisterCommandBuffer(cmd);
    return CommandBufferHandle(id);
}

void D3D12Device::destroyCommandBufferImpl(CommandBufferHandle handle) {
    if (handle == handles::INVALID_COMMAND_BUFFER) return;
    d3d12::D3D12CommandBufferImpl* cmd = GetCommandBuffer(handle);
    if (!cmd) return;
    // A failed shared Signal can leave an executed list without a fence.
    // A failed wait does not prove that the allocator can be released.
    const bool unconfirmed = uploadRing_.Failed() ||
        (cmd->GetState() == CommandBufferState::Submitted && !cmd->WaitForCompletion());
    if (unconfirmed && !IsDeviceRemoved() && !WaitIdleConfirmed()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] retaining list pending confirmed GPU completion";
        return;
    }
    UnregisterCommandBuffer(handle);
    commandBufferAllocator_.Free(static_cast<u32>(handle));
}

u64 D3D12Device::ExecuteAndSignal(ID3D12GraphicsCommandList* list) {
    if (!list || !graphicsQueue_) return 0;
    // R21-D：pre-execute drain——录制期验证消息（API 调用点即入存储）在
    // ExecuteCommandLists 之前落盘。放在 ExecuteAndSignal（而非仅 submitImpl）
    // 是因为共享测试宿主（M1-M6）走命令缓冲直连 Submit
    //（D3D12CommandBufferImpl::submitImpl → 本函数），不经 submitImpl——
    // 直连路径若缺 pre drain，层内在 ExecuteCommandLists 里 AV（二十测
    // D3D12SDKLayers+0xf2d3e 崩溃形态）时录制期消息全部随进程丢失。
    DrainInfoQueueMessages("pre-execute");
    if (!uploadRing_.SubmitRecordedBuffers()) {
        DrainInfoQueueMessages("copy-submit-failed");
        return 0;
    }
    ID3D12CommandList* lists[] = {list};
    graphicsQueue_->ExecuteCommandLists(1, lists);
    // R21-D：post-execute drain——debug 层对命令列表的提交期验证
    //（ExecuteCommandLists 内同步执行）在此已入存储。
    DrainInfoQueueMessages("post-execute");
    const u64 target = fencePool_.NextTarget();
    if (!fencePool_.Signal(graphicsQueue_.Get(), target)) {
        uploadRing_.failed_ = true;
        return 0;
    }
    descriptorHeaps_.OnSubmit(target);
    uploadRing_.OnSubmitConsumed(target);
    return target;
}

bool D3D12Device::submitImpl(const QueueSubmitInfo& info) {
    if (info.cmdBuffer == handles::INVALID_COMMAND_BUFFER) return false;
    d3d12::D3D12CommandBufferImpl* cmd = GetCommandBuffer(info.cmdBuffer);
    if (!cmd || !cmd->GetCommandList()) return false;
    // R12-D：未闭合列表提交护栏（宿主常忽略 End() 返回值；未闭合列表被
    // ExecuteCommandLists 即 RemoveDevice——见 IsRecording 注释）。
    if (cmd->IsRecording()) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] submit rejected: command list still recording "
               "(End/Close failed or not called) - refusing to execute an "
               "unclosed list"
            << std::endl;
        return false;
    }

    // Match direct Submit. Reset closes a canceled list, it does not make it executable.
    if (!cmd->CanSubmit() || !cmd->ValidateTables()) return false;

    // 设备丢失 fail-fast 观测。
    const HRESULT reason = device_->GetDeviceRemovedReason();
    if (reason != S_OK) {
        reportDeviceRemoval(reason);
        return false;
    }

    d3d12::D3D12SyncObject* sync = nullptr;
    if (info.signalFence != handles::INVALID_SYNC) {
        sync = GetSync(info.signalFence);
        if (!sync || !sync->GetFence()) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] invalid signalFence";
            return false;
        }
    }

    // wait/signalSemaphore：D3D12 无 GPU-GPU semaphore——接受并忽略
    // （单 DIRECT 队列有序；一次提示在 D3D12SwapChain/D3D12Sync 层）。
    // 提交边界状态衰减（tracker）：GPU 在 ExecuteCommandLists 完成后对
    // buffer 全衰减、提升态纹理衰减——tracker 在提交时点推进建模。
    (void)stateTracker_.OnSubmitBoundary();

    // R21-D：pre/post-execute drain 均在 ExecuteAndSignal 内（直连 Submit
    // 路径与 submitImpl 共享；见 ExecuteAndSignal 注释）。
    const u64 target = ExecuteAndSignal(cmd->GetCommandList());
    if (target == 0) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] ExecuteCommandLists/Signal failed" << std::endl;
        return false;
    }

    // 帧槽设施的护栏登记（该提交消费本槽描述符/staging 分配）。
    cmd->OnDeviceSubmit(target);
    cmd->OnSubmitted(frameTraceBeginFrameSeq_, target);
    // The shared fence already covers the list even if a secondary signal fails.
    cmd->SetState(CommandBufferState::Submitted);

    // R21-C 逐提交埋点 + 宿主帧生命周期探测器：连续多次提交而无
    // BeginFrame（submitSeq 持续领先 beginFrameSeq）说明宿主不驱动设备帧
    // 循环——此时帧槽轮转/上传环轮转/GC 全部静止（M 系列测试 harness 的
    // 实测形态；黑帧排查先确认身处哪种宿主形态再谈轮转竞态）。
    ++frameTraceSubmitSeq_;
    if (frameTraceSubmitSeq_ > frameTraceBeginFrameSeq_ + 1
        && !frameTraceWarnedNoBeginFrame_) {
        frameTraceWarnedNoBeginFrame_ = true;
        PRIMAL_LOG_STREAM(Warn, "RHI.D3D12")
            << "[D3D12FrameTrace] host submits without device BeginFrame ("
            << frameTraceSubmitSeq_ << " submits / "
            << frameTraceBeginFrameSeq_ << " beginFrames) — frame-slot "
               "rotation / upload-ring rotation / GC are ALL INERT in this "
               "session (per-slot bump is monotonic until capacity)"
            << std::endl;
    }
    if (FrameTraceEnabled()) {
        const u32 ringSlot = uploadRing_.TraceCurrentSlot();
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12FrameTrace] submit#" << frameTraceSubmitSeq_
            << " target=" << target
            << " completed=" << fencePool_.GetCompletedValue()
            << " frameIndex=" << currentFrameIndex_
            << " descMain=" << descriptorHeaps_.MainLinearBump()
            << "/" << descriptorHeaps_.MainLinearCapacity()
            << " descSampler=" << descriptorHeaps_.SamplerLinearBump()
            << "/" << descriptorHeaps_.SamplerLinearCapacity()
            << " migrations=" << frameTraceMigrations_
            << " setCreates=" << frameTraceSetCreates_
            << " ring[slot" << ringSlot << "]="
            << uploadRing_.TraceSlotOffset(ringSlot)
            << "/" << uploadRing_.TraceSlotCapacity(ringSlot)
            << " ringPending=" << uploadRing_.TraceSlotPendingCount(ringSlot)
            << " ringLastUse=" << uploadRing_.TraceSlotLastUseTarget(ringSlot)
            << std::endl;
    }
    frameTraceMigrations_ = 0;
    frameTraceSetCreates_ = 0;

    if (sync && FAILED(graphicsQueue_->Signal(sync->GetFence(), sync->NextSignalValue()))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] signalFence Signal failed" << std::endl;
        return false;
    }
    return true;
}

// ============================================================================
// Sync（per-object ID3D12Fence；单调目标值，无 reset 竞态）
// ============================================================================

SyncHandle D3D12Device::createSyncImpl() {
    const u32 id = syncAllocator_.Allocate();
    d3d12::D3D12SyncObject* sync = syncAllocator_.Get(id);
    if (!sync || !sync->Initialize(device_.Get())) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] sync create failed" << std::endl;
        syncAllocator_.Free(id);
        return handles::INVALID_SYNC;
    }
    // 初始 completed=0 且 lastSignal=0：首帧 WaitForSync 立即通过（对齐
    // Vulkan createSyncImpl 的"初始 signaled"语义；单调值免 reset）。
    return SyncHandle(id);
}

bool D3D12Device::waitForSyncImpl(SyncHandle handle, u32 timeoutMs) {
    d3d12::D3D12SyncObject* sync = GetSync(handle);
    if (!sync) return false;
    return sync->Wait(sync->LastSignalValue(), timeoutMs);
}

void D3D12Device::destroySyncImpl(SyncHandle handle) {
    if (handle == handles::INVALID_SYNC) return;
    syncAllocator_.Free(static_cast<u32>(handle));
}

// ============================================================================
// Query pool（P0：D3D12 GPU 时间戳 query heap + readback + fence 后读回）
// ============================================================================

QueryPoolHandle D3D12Device::createQueryPoolImpl(const QueryPoolDesc& desc) {
    if (!device_ || desc.queryCount == 0) return handles::INVALID_QUERY_POOL;
    const u32 id = queryPoolAllocator_.Allocate();
    d3d12::D3D12QueryPool* pool = queryPoolAllocator_.Get(id);
    if (!pool || !pool->Initialize(device_.Get(), desc.type, desc.queryCount, timestampFrequencyHz_)) {
        queryPoolAllocator_.Free(id);
        return handles::INVALID_QUERY_POOL;
    }
    return QueryPoolHandle(id);
}

void D3D12Device::destroyQueryPoolImpl(QueryPoolHandle handle) {
    if (handle == handles::INVALID_QUERY_POOL) return;
    d3d12::D3D12QueryPool* pool = GetQueryPool(handle);
    if (!pool) return;
    // Graph growth can replace the pool while a submitted list still
    // references its query heap and readback storage.
    auto retired = std::make_shared<d3d12::D3D12QueryPool>(std::move(*pool));
    queryPoolAllocator_.Free(static_cast<u32>(handle));
    gc_.DeferredDestroy([retired = std::move(retired)] { retired->Shutdown(); });
}

bool D3D12Device::getQueryPoolResultsImpl(QueryPoolHandle handle, u32 firstQuery,
                                          u32 queryCount, void* data, size_t stride) {
    d3d12::D3D12QueryPool* pool = GetQueryPool(handle);
    if (!pool) return false;
    const u64 completed = fencePool_.GetCompletedValue();
    return pool->GetResults(firstQuery, queryCount, data, stride, completed);
}

// ============================================================================
// Sampler（F1-3/F1-5：sampler 堆持久槽位）
// ============================================================================

SamplerHandle D3D12Device::createSamplerImpl(const SamplerDesc& desc) {
    const u32 id = samplerAllocator_.Allocate();
    d3d12::D3D12Sampler* sampler = samplerAllocator_.Get(id);
    if (!sampler || !sampler->Initialize(device_.Get(), descriptorHeaps_, desc)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] sampler create failed" << std::endl;
        samplerAllocator_.Free(id);
        return handles::INVALID_SAMPLER;
    }
    sampler->SetHandle(SamplerHandle(id));
    return SamplerHandle(id);
}

void D3D12Device::destroySamplerImpl(SamplerHandle handle) {
    if (handle == handles::INVALID_SAMPLER) return;
    d3d12::D3D12Sampler* sampler = GetSampler(handle);
    if (!sampler) return;
    // 槽位释放走 GC（in-flight 帧可能仍引用该 sampler 描述符副本）。
    // 只捕获槽位值（不捕获对象指针——free_list 槽位可能先于 GC 被复用）。
    const u32 slot = sampler->Slot();
    d3d12::D3D12DescriptorHeapManager* heaps = &descriptorHeaps_;
    gc_.DeferredDestroy([slot, heaps]() { heaps->FreeSampler(slot); });
    samplerAllocator_.Free(static_cast<u32>(handle));
}

// ============================================================================
// Descriptor set 层（F1-5 + 绑定模型契约）
// ============================================================================

DescriptorSetLayoutHandle D3D12Device::createDescriptorSetLayoutImpl(
    const DescriptorSetLayoutDesc& desc) {
    const u32 id = descriptorSetLayoutAllocator_.Allocate(*this, desc);
    d3d12::D3D12DescriptorSetLayout* layout = descriptorSetLayoutAllocator_.Get(id);
    if (!layout || !layout->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] descriptor set layout create failed" << std::endl;
        descriptorSetLayoutAllocator_.Free(id);
        return handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    return DescriptorSetLayoutHandle(id);
}

void D3D12Device::destroyDescriptorSetLayoutImpl(DescriptorSetLayoutHandle handle) {
    if (handle == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return;
    // r9 幂等防护：同 buffer/texture 守卫（见 destroyShaderImpl 注）。
    if (!GetDescriptorSetLayout(handle)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] double-free descriptor set layout handle=" << handle
            << " — skipping" << std::endl;
        return;
    }
    descriptorSetLayoutAllocator_.Free(static_cast<u32>(handle));
}

PipelineLayoutHandle D3D12Device::createPipelineLayoutImpl(const PipelineLayoutDesc& desc) {
    const u32 id = pipelineLayoutAllocator_.Allocate(*this, desc);
    d3d12::D3D12PipelineLayout* layout = pipelineLayoutAllocator_.Get(id);
    if (!layout || !layout->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] pipeline layout create failed "
                                        << "(root signature budget/serialize)" << std::endl;
        pipelineLayoutAllocator_.Free(id);
        return handles::INVALID_PIPELINE_LAYOUT;
    }
    return PipelineLayoutHandle(id);
}

void D3D12Device::destroyPipelineLayoutImpl(PipelineLayoutHandle handle) {
    if (handle == handles::INVALID_PIPELINE_LAYOUT) return;
    // r9 幂等防护：同 buffer/texture 守卫（见 destroyShaderImpl 注）。
    if (!GetPipelineLayout(handle)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] double-free pipeline layout handle=" << handle
            << " — skipping" << std::endl;
        return;
    }
    pipelineLayoutAllocator_.Free(static_cast<u32>(handle));
}

DescriptorSetHandle D3D12Device::createDescriptorSetImpl(const DescriptorSetDesc& desc) {
    const u32 id = descriptorSetAllocator_.Allocate(*this, desc);
    d3d12::D3D12DescriptorSet* set = descriptorSetAllocator_.Get(id);
    if (!set || !set->Initialize()) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] descriptor set create failed "
                                        << "(frame-slot descriptor capacity?)" << std::endl;
        descriptorSetAllocator_.Free(id);
        return handles::INVALID_DESCRIPTOR_SET;
    }
    if (descriptorHeaps_.stableTables_) {
        set->sources_.main.resize(set->MainCount());
        set->sources_.samplers.resize(set->SamplerCount());
    }
    {
        auto* trace = d3d12::twin_audit::Active();
        if (trace) trace->Create(id, d3d12::twin_audit::Location(*set));
        if ((trace && trace->ExactEnabled()) || descriptorHeaps_.stableTables_) {
            const auto* layout = GetDescriptorSetLayout(set->GetLayout());
            if (!layout) {
                if (descriptorHeaps_.stableTables_) RejectTable("missing set layout");
                else if (trace) trace->Unknown();
            } else for (const auto& b : layout->GetBindings()) {
                if (!d3d12::UsesExactComputeView(b)) continue;
                const bool image = b.descriptorType != DescriptorType::StorageBuffer;
                if (!image && !b.readonly) continue;
                d3d12::D3D12DescriptorSetLayout::BindingClass row;
                if (layout->QueryBindingTyped(b.binding, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, row) &&
                    row.hasMain && !row.twin && row.count == 1 && row.mainOffset < set->MainCount()) {
                    if (trace && trace->ExactEnabled()) trace->ExpectRead(id, b.binding, row.mainOffset, image);
                    if (descriptorHeaps_.stableTables_) {
                        using Kind = d3d12::DescriptorSource::Kind;
                        set->sources_.main[row.mainOffset].kind = image ? Kind::TextureSrv : Kind::Buffer;
                    }
                } else if (descriptorHeaps_.stableTables_) RejectTable("unresolved exact read");
                else if (trace) trace->Unknown();
            }
        }
    }
    ++frameTraceSetCreates_;  // R21-C：FRAME_TRACE 逐提交计数
    return DescriptorSetHandle(id);
}

void D3D12Device::destroyDescriptorSetImpl(DescriptorSetHandle handle) {
    if (handle == handles::INVALID_DESCRIPTOR_SET) return;
    // r9 幂等防护：同 buffer/texture 守卫（见 destroyShaderImpl 注）。
    // BlurPass 早失败路径曾以未初始化的 setPool_ 垃圾句柄批量走到这里。
    if (!GetDescriptorSet(handle)) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] double-free descriptor set handle=" << handle
            << " — skipping" << std::endl;
        return;
    }
    if (descriptorHeaps_.stableTables_) {
        for (const auto& src : GetDescriptorSet(handle)->sources_.main)
            if (src.kind == d3d12::DescriptorSource::Kind::Buffer)
                descriptorHeaps_.bufferViewSources_.Free(src.slot);
    }
    if (auto* trace = d3d12::twin_audit::Active()) trace->Free(handle);
    descriptorSetAllocator_.Free(static_cast<u32>(handle));
}

bool D3D12Device::RejectTable(const char* reason) {
    // Barrier state is advanced while recording. Do not resume this device
    // after dropping such a list, even if the queue later becomes idle.
    if (!descriptorFailure_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] rejected descriptor table: " << reason;
        if (auto* trace = d3d12::twin_audit::Active()) trace->Unknown();
    }
    descriptorFailure_ = true;
    return false;
}

bool D3D12Device::ValidateSource(const d3d12::DescriptorSource& source) {
    using Kind = d3d12::DescriptorSource::Kind;
    switch (source.kind) {
        case Kind::TextureSrv:
        case Kind::TextureUav: {
            auto* texture = textureAllocator_.GetChecked(source.handle);
            return texture && source.slot == (source.kind == Kind::TextureSrv ?
                texture->SrvSlot() : texture->UavSlot());
        }
        case Kind::Buffer:
            return bufferAllocator_.IsValidHandle(source.handle);
        case Kind::Sampler: {
            auto* sampler = samplerAllocator_.GetChecked(source.handle);
            return sampler && source.slot == sampler->Slot();
        }
        default: return false;
    }
}

bool D3D12Device::PrepareStableTable(d3d12::D3D12DescriptorSet* set, bool writing) {
    if (descriptorFailure_) return false;
    if (!set) return RejectTable("unresolved set");
    auto& sources = set->sources_;
    auto& heaps = descriptorHeaps_;
    const u64 epoch = heaps.SlotEpoch(currentFrameIndex_);
    const bool fresh = sources.NeedsRange(writing, set->OwnerSlot(), set->OwnerEpoch(), currentFrameIndex_, epoch);
    if (!writing && !sources.Valid([this](const auto& source) { return ValidateSource(source); }))
        return RejectTable("unwritten required view or expired generation");
    // Fully rewritten tables need no old resource at all. Wait until bind
    // to validate the final contents and materialize a new immutable range.
    if (!fresh && (writing || sources.published)) return true;
    u32 base = set->BaseSlot();
    if (fresh && set->MainCount() && !heaps.AllocShaderVisible(set->MainCount(), base))
        return RejectTable("main range exhausted");
    if (!writing) {
        if (set->SamplerCount() && !ResolveSharedSamplerRegion(set))
            return RejectTable("sampler range exhausted");
        for (u32 i = 0; i < set->MainCount(); ++i) {
            const auto& src = sources.main[i];
            if (src.kind == d3d12::DescriptorSource::Kind::Empty) continue;
            const auto cpu = src.kind == d3d12::DescriptorSource::Kind::Buffer
                ? heaps.CbvSrvUavLimboCpuHandle(src.slot) : heaps.CbvSrvUavShadowCpuHandle(src.slot);
            device_->CopyDescriptorsSimple(1, heaps.CbvSrvUavShadowCpuHandle(base + i), cpu,
                                           D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            heaps.CopyCbvSrvUavShadowToVisible(base + i);
        }
    }
    if (fresh) ++frameTraceMigrations_;
    set->baseSlot_ = base;
    set->ownerSlot_ = currentFrameIndex_;
    set->ownerEpoch_ = epoch;
    sources.published = !writing;
    return true;
}

void D3D12Device::EnsureSetRegionCurrent(d3d12::D3D12DescriptorSet* set, u64 srcHandle) {
    if (!set) return;
    // R21-C 时效判定 = (帧槽, 纪元) 双键。旧判定只比 ownerSlot ==
    // currentFrameIndex_：set 恰好隔一整个槽周期（3 帧）未被触碰后同槽
    // 回归时通过判定，但其区段早已被该槽新一轮 BeginFrame 回收（bump 归零
    // 后重分配给其他 set）→ 两个 set 共享同段槽位、描述符互踩（黑帧/错图
    // 根因族）。纪元不匹配 → 走迁移路径重分配。注意迁移在绑定与写入两路
    // 都触发（BindDescriptorSets / updateDescriptorSetsImpl 均调本函数）。
    if (set->OwnerSlot() == currentFrameIndex_
        && set->OwnerEpoch() == descriptorHeaps_.SlotEpoch(currentFrameIndex_)) {
        return;  // 同槽同纪元——区段仍有效
    }
    // R22-S1：该早退对共享 sampler 区段同样安全——共享条目与 set 戳在写
    // 入/解析路径上同帧落值（锁步；写路径物化不推 set 戳，但物化只发生在
    // set 戳已然同帧的窗口内，详见 ResolveSamplerRegionForWrite 注）。
    //
    // R22-S1 结构变化：主堆区段照旧按 set 戳整体迁移；sampler 区段分两路
    // ——共享区段（内容条目管辖）走 ResolveSharedSamplerRegion 按条目自身
    // 的 (slot, epoch) 解析/重建，私有区段（未注册共享，如条目表满降级或
    // 未写入内容的既有形态）保留原拷贝迁移。R19-4"先全部分配、后统一
    // 提交"语义保留：任一分配/解析失败 = 整次放弃，set 时效戳零改动。
    const u32 oldBase = set->BaseSlot();
    const u32 oldOwnerSlot = set->OwnerSlot();
    const u64 oldOwnerEpoch = set->OwnerEpoch();
    ID3D12Device* native = device_.Get();
    d3d12::D3D12DescriptorHeapManager& heaps = descriptorHeaps_;

    // R19-4 迁移段断言布防（Windows Debug）：旧区段基槽+数量必须在堆容量内
    //——十八测 SDKLayers 内部 0xC0000005 的容量冲突假说若成立，断言先崩
    // 在本函数（调用栈直接给出 set 的基槽/数量），而非 D3D12 运行时内部。
    // R22-S1：sampler 区段懒物化后可能尚未有区间（kInvalidSlot）——断言
    // 仅在已有区间时上界检查。
    assert(set->MainCount() == 0
           || set->BaseSlot() < heaps.CbvSrvUavCapacity());
    assert(set->MainCount() == 0
           || set->MainCount() <= heaps.CbvSrvUavCapacity() - set->BaseSlot());
    assert(set->SamplerCount() == 0
           || set->SamplerBaseSlot() == d3d12::D3D12DescriptorHeapManager::kInvalidSlot
           || set->SamplerBaseSlot() < heaps.SamplerCapacity());
    assert(set->SamplerBaseSlot() == d3d12::D3D12DescriptorHeapManager::kInvalidSlot
           || set->SamplerCount() <= heaps.SamplerCapacity() - set->SamplerBaseSlot());

    // R19-4 半迁移修复语义（先分配后提交）：
    //   - 主区段：AllocShaderVisible 先行（失败 = 整次放弃）；
    //   - sampler 私有区段：AllocSamplerRange 先行（失败 = 整次放弃）；
    //   - sampler 共享区段：无先行分配（ResolveSharedSamplerRegion 内部
    //     物化时分配；失败同样整次放弃——set 戳不动，下次重试）。
    u32 newBase = 0, newSamplerBase = 0;
    const bool migrateMain = set->MainCount() > 0;
    const bool samplerBaseValid = set->SamplerCount() > 0
        && set->SamplerBaseSlot() != d3d12::D3D12DescriptorHeapManager::kInvalidSlot;
    const bool resolveSharedSampler = samplerBaseValid && set->SamplerRegionShared();
    const bool migratePrivateSampler = samplerBaseValid && !set->SamplerRegionShared();
    if (migrateMain && !heaps.AllocShaderVisible(set->MainCount(), newBase)) return;
    if (migratePrivateSampler
        && !heaps.AllocSamplerRange(set->SamplerCount(), newSamplerBase)) return;

    // 主区段迁移（内容逐描述符拷贝——heap 描述符自包含）。
    // R13/T1：源改 shadow 堆（原实现读 visible 堆作源 = debug-layer
    // #654 COPY_DESCRIPTORS_WRITE_ONLY_DESCRIPTOR，Windows 十二测全部
    // exit 2170 的直接根因）；迁移同时维护镜像不变量（shadow(new) 先收
    // 下旧内容，再 shadow(new)→visible(new) 合法方向下发）。
    // R23：同槽旧纪元（cbIdx 三缓冲 set 每第 3 帧回归本槽）时 shadow 旧
    // 区段已随本帧 BeginFrame 回收、可能被本帧更早分配覆写——直接从 shadow
    // 拷贝既触发 #653 区间重叠 UB（Windows CI 400 帧实测 22147 次，
    // ~55/帧），也可能静默拷入垃圾描述符。修法：同槽且 limbo 快照纪元匹配
    //（上一轮）→ 从 limbo 堆取保真源；同槽但隔 ≥2 个槽周期（内容已不可
    // 恢复）→ 跳过内容拷贝（区域交由写入路径重建——主链路逐帧 set 均全量
    // 重写，实测唯一依赖迁移内容的是不完整重写的边角 set，其内容在该场景
    // 下本已丢失）；跨槽源槽未回收，维持 shadow 源不变。
    if (migrateMain) {
        const bool sameSlotStale = oldOwnerSlot == currentFrameIndex_;
        const bool fromLimbo = sameSlotStale
            && heaps.CbvSrvUavLimboMatches(oldOwnerSlot, oldOwnerEpoch);
        // With a recycled source slot, the shadow copy no longer proves the old table.
        if (auto* trace = d3d12::twin_audit::Active(); trace && !sameSlotStale &&
            oldOwnerEpoch != heaps.SlotEpoch(oldOwnerSlot)) trace->Unknown();
        if (sameSlotStale && !fromLimbo) {
            if (auto* trace = d3d12::twin_audit::Active()) trace->Unknown();
            // R41：全量打点（去 warned-once 已在 R39 落地）——22 条/轮
            // 已确认；本轮补帧号+序列号+base 归属（旧区段地址即 set 身份）。
            static std::atomic<u32> s_blSeq{0};
            PRIMAL_LOG_STREAM(Warn, "RHI.D3D12")
                << "[D3D12Device] beyond-limbo #" << s_blSeq.fetch_add(1, std::memory_order_relaxed)
                << " slot=" << oldOwnerSlot << " epoch=" << oldOwnerEpoch
                << " old_base=" << oldBase
                << " new_base=" << set->BaseSlot()
                << " main_count=" << set->MainCount()
                << std::endl;
        }
        if (!sameSlotStale || fromLimbo) {
            native->CopyDescriptorsSimple(
                set->MainCount(), heaps.CbvSrvUavShadowCpuHandle(newBase),
                fromLimbo ? heaps.CbvSrvUavLimboCpuHandle(set->BaseSlot())
                          : heaps.CbvSrvUavShadowCpuHandle(set->BaseSlot()),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        }
        heaps.CopyCbvSrvUavShadowToVisible(newBase, set->MainCount());
        set->baseSlot_ = newBase;
    }
    bool samplerResolved = true;
    if (resolveSharedSampler) {
        samplerResolved = ResolveSharedSamplerRegion(set);
    } else if (migratePrivateSampler) {
        // R23：私有 sampler 区段同款三路源选择（语义同主区段注释）。
        const bool sameSlotStaleSampler = oldOwnerSlot == currentFrameIndex_;
        const bool fromLimboSampler = sameSlotStaleSampler
            && heaps.SamplerLimboMatches(oldOwnerSlot, oldOwnerEpoch);
        if (!sameSlotStaleSampler || fromLimboSampler) {
            native->CopyDescriptorsSimple(
                set->SamplerCount(), heaps.SamplerShadowCpuHandle(newSamplerBase),
                fromLimboSampler ? heaps.SamplerLimboCpuHandle(set->SamplerBaseSlot())
                                 : heaps.SamplerShadowCpuHandle(set->SamplerBaseSlot()),
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
        }
        heaps.CopySamplerShadowToVisible(newSamplerBase, set->SamplerCount());
        set->samplerBaseSlot_ = newSamplerBase;
    }
    if (!samplerResolved) return;  // 共享解析失败：戳不推进（下次重试；主区段新段白烧随槽回收）
    set->ownerSlot_ = currentFrameIndex_;
    set->ownerEpoch_ = descriptorHeaps_.SlotEpoch(currentFrameIndex_);  // R21C：新分配戳
    ++frameTraceMigrations_;
    if (FrameTraceEnabled()) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12FrameTrace] set migrate: oldBase=" << oldBase
            << " oldOwner=(" << oldOwnerSlot << "," << oldOwnerEpoch << ")"
            << " -> newBase=" << set->BaseSlot()
            << " count=" << set->MainCount()
            << " samplerBase=" << set->SamplerBaseSlot()
            << " samplerShared=" << (resolveSharedSampler ? 1 : 0)
            << " newOwner=(" << set->OwnerSlot() << "," << set->OwnerEpoch()
            << ")" << std::endl;
    }
}

bool D3D12Device::ResolveSharedSamplerRegion(d3d12::D3D12DescriptorSet* set) {
    using d3d12::SamplerTableSharingPolicy;
    d3d12::D3D12DescriptorHeapManager& heaps = descriptorHeaps_;
    d3d12::SamplerTableSharingPolicy& sharing = heaps.SamplerSharing();
    const u32 count = set->SamplerCount();
    const u32 slot = currentFrameIndex_;
    const u64 epoch = heaps.SlotEpoch(slot);
    const u64 key = d3d12::HashSamplerTable(set->SamplerSrcSlots(), count);
    const u32 hit = sharing.FindActive(key, slot, epoch, set->SamplerSrcSlots(), count);
    if (hit != SamplerTableSharingPolicy::kInvalidIndex) {
        set->samplerBaseSlot_ = sharing.EntryBaseSlot(hit);  // 刷新快照（条目可能已被重建到新基槽）
        return true;
    }
    const u32 stale = sharing.FindByKey(key, set->SamplerSrcSlots(), count);
    if (stale == SamplerTableSharingPolicy::kInvalidIndex && heaps.stableTables_) {
        // A first bind or private fallback can be rebuilt from validated
        // persistent sampler slots. Never resurrect an old physical range.
        u32 base = 0;
        if (!heaps.MaterializeSamplerRange(set->SamplerSrcSlots(), count, base)) return false;
        set->samplerRegionShared_ = sharing.Register(key, base, slot, epoch, set->SamplerSrcSlots(), count)
            != SamplerTableSharingPolicy::kInvalidIndex;
        set->samplerBaseSlot_ = base;
        return true;
    }
    if (stale == SamplerTableSharingPolicy::kInvalidIndex) {
        // 条目缺失：仅可能是 sampler 持久槽 purge（SamplerHandle 销毁，见
        // FreeSampler）。不按处方重建——处方引用的持久槽可能已复用为不同
        // 采样器；维持快照并告警（引用已销毁 sampler 的 set 属 Vulkan 同款
        // UB：spec 禁止销毁仍被 descriptor set 引用的 sampler）。
        // 告警一次性：轮转宿主里受影响的 set 每帧都会走到这里。
        if (!warnedSharedSamplerRegionMissing_) {
            warnedSharedSamplerRegionMissing_ = true;
            PRIMAL_LOG_STREAM(Warn, "RHI")
                << "[D3D12Device] shared sampler region missing for set prescription "
                   "(sampler destroyed while sets still reference it?); keeping last "
                   "resolved range (warned once)" << std::endl;
        }
        return true;  // 快照可用（本槽未被回收前内容未变）；不阻塞绑定
    }
    u32 base = 0;
    if (!heaps.MaterializeSamplerRange(set->SamplerSrcSlots(), count, base)) {
        return false;  // 耗尽日志已打；set 戳不推进，下次重试
    }
    sharing.Activate(stale, base, slot, epoch);
    set->samplerBaseSlot_ = base;
    return true;
}

u32 D3D12Device::ResolveSamplerRegionForWrite(d3d12::D3D12DescriptorSet* set,
                                              const WriteDescriptorSet* writes,
                                              u32 writeCount, u32 currentWrite) {
    using d3d12::SamplerTableSharingPolicy;
    d3d12::D3D12DescriptorHeapManager& heaps = descriptorHeaps_;
    d3d12::SamplerTableSharingPolicy& sharing = heaps.SamplerSharing();
    const u32 count = set->SamplerCount();
    if (count == 0 || !writes) return d3d12::D3D12DescriptorHeapManager::kInvalidSlot;

    // prescan：终态处方 = 当前处方 + 本调用内该 set 的全部 sampler 写入
    //（含当前 write，前向窗口到调用尾；同 set 更早 write 的效果已在当前
    // 处方里）。终态一次解析，跳过中间内容状态——宿主"binding 分多次
    // Update 写入"时不会为中间态各占一段。同调用内逐 write 重复解析收敛
    // 同一终态 → 同一基槽（幂等，无需跨 write 缓存）。
    utl::vector<u32> finalSrc(set->SamplerSrcSlots(), set->SamplerSrcSlots() + count);
    d3d12::D3D12DescriptorSetLayout* layout = GetDescriptorSetLayout(set->GetLayout());
    if (!layout) return d3d12::D3D12DescriptorHeapManager::kInvalidSlot;
    for (u32 scan = currentWrite; scan < writeCount; ++scan) {
        const WriteDescriptorSet& pending = writes[scan];
        if (pending.dstSet != writes[currentWrite].dstSet) continue;
        d3d12::D3D12DescriptorSetLayout::BindingClass pendingInfo;
        // R12-B：sampler 行精确取（同 binding 双声明时首匹配可能落非 sampler
        // 行而漏算终态处方）；无 sampler 行再回退首匹配。
        if (!layout->QueryBindingWithSampler(pending.dstBinding, pendingInfo)
            && !layout->QueryBinding(pending.dstBinding, pendingInfo)) continue;
        if (!pendingInfo.hasSampler || !pending.imageInfo) {
            continue;
        }
        // 以下跳过条件逐条镜像 updateDescriptorSetsImpl 的逐项分支次序
        //（buffer 路径优先于 image 路径；Combined 绑定的纹理无效 = 整项
        // 跳过，其 sampler 亦不写）——prescan 与"原逐项写入会落下的内容"
        // 必须逐位一致，终态处方才是该 set 真实的 sampler 表内容。
        if (pendingInfo.hasMain && pending.bufferInfo) continue;
        for (u32 item = 0; item < pending.descriptorCount; ++item) {
            const DescriptorImageInfo& pendingImage = pending.imageInfo[item];
            if (pendingInfo.hasMain) {
                d3d12::D3D12Texture* texture = GetTexture(pendingImage.imageView);
                if (!texture) continue;
                const u32 srcSlot = pendingInfo.mainType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                    ? texture->UavSlot() : texture->SrvSlot();
                if (srcSlot == d3d12::D3D12Texture::kInvalidDescriptorSlot) continue;
            }
            d3d12::D3D12Sampler* sampler = GetSampler(pendingImage.sampler);
            if (!sampler) continue;
            const u32 idx = pendingInfo.samplerOffset + pending.dstArrayElement + item;
            // R19-4 断言布防延伸：写入项越出 sampler 表长（dstArrayElement/
            // descriptorCount 超 layout 声明）。共享区间下越界 = 踩到相邻
            // 内容的区间——Release 也必须拒绝（原实现此处只有堆容量断言）。
            assert(idx < count);
            if (idx >= count) continue;
            finalSrc[idx] = sampler->Slot();
        }
    }

    const u32 slot = currentFrameIndex_;
    const u64 epoch = heaps.SlotEpoch(slot);
    const u64 key = d3d12::HashSamplerTable(finalSrc.data(), count);
    const u32 hit = sharing.FindActive(key, slot, epoch, finalSrc.data(), count);
    if (hit != SamplerTableSharingPolicy::kInvalidIndex) {
        // 内容已在本槽物化：直接共享——区间内容即终态处方，本 set 零写入。
        set->samplerRegionShared_ = true;
        set->samplerBaseSlot_ = sharing.EntryBaseSlot(hit);
        set->samplerSrcSlots_.assign(finalSrc.data(), finalSrc.data() + count);
        return set->samplerBaseSlot_;
    }
    u32 base = 0;
    if (!heaps.MaterializeSamplerRange(finalSrc.data(), count, base)) {
        // 耗尽日志已打。set 的处方/快照零改动（本次写入未生效，同原实现
        // 对无效项的静默跳过口径；调用方跳过该 write 的 sampler 项）。
        return d3d12::D3D12DescriptorHeapManager::kInvalidSlot;
    }
    const u32 stale = sharing.FindByKey(key, finalSrc.data(), count);
    if (stale != SamplerTableSharingPolicy::kInvalidIndex) {
        sharing.Activate(stale, base, slot, epoch);   // 过期条目复活（重建落位）
        set->samplerRegionShared_ = true;
    } else {
        const bool registered =
            sharing.Register(key, base, slot, epoch, finalSrc.data(), count)
                != SamplerTableSharingPolicy::kInvalidIndex;
        // 表满降级：私有区间（内容正确，仅不共享；随 set 戳拷贝迁移）。
        set->samplerRegionShared_ = registered;
        if (registered) {
            // R22-S1 诊断（有界：每唯一内容一行）：新内容物化证据——init 期
            // 的内容数与共享效果从日志直接可数。
            heaps.LogSamplerSharingStats("new unique sampler content");
        }
    }
    set->samplerBaseSlot_ = base;
    set->samplerSrcSlots_.assign(finalSrc.data(), finalSrc.data() + count);
    return base;
}

void D3D12Device::updateDescriptorSetsImpl(u32 writeCount, const WriteDescriptorSet* writes) {
    if (!writes || writeCount == 0) return;
    ID3D12Device* native = device_.Get();

    // R30：image desc 写跳过去重（(set,binding,kind) 一次性）——r29 实证
    // 封顶 32×2 全被 init 期孪生行合法跳过占满，帧期信号（TAA/tonemap/
    // deferred set 若真有跳过）被淹没。去重后每 (set,binding,kind) 至多一行。
    struct SkipKey { u32 set; u32 binding; u32 kind; };
    static SkipKey s_seen[128];
    static std::atomic<u32> s_seenCount{0};
    auto skipSeenOrRecord = [&](u32 s, u32 b, u32 k) {
        const u32 n = s_seenCount.load(std::memory_order_relaxed);
        const u32 cap = n < 128u ? n : 128u;
        for (u32 i = 0; i < cap; ++i)
            if (s_seen[i].set == s && s_seen[i].binding == b && s_seen[i].kind == k) return true;
        const u32 idx = s_seenCount.fetch_add(1, std::memory_order_relaxed);
        if (idx < 128u) { s_seen[idx] = {s, b, k}; return false; }
        return true;
    };

    auto* trace = d3d12::twin_audit::Active();
    for (u32 w = 0; w < writeCount; ++w) {
        const WriteDescriptorSet& write = writes[w];
        d3d12::D3D12DescriptorSet* set = GetDescriptorSet(write.dstSet);
        const bool stable = descriptorHeaps_.stableTables_;
        if (stable && !PrepareStableTable(set, true)) return;
        const auto rejectWrite = [&](const char* reason) {
            if (!descriptorFailure_) {
                PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] descriptor write set=" << write.dstSet
                    << " binding=" << write.dstBinding << " type=" << static_cast<u32>(write.descriptorType)
                    << " count=" << write.descriptorCount;
            }
            RejectTable(reason);
        };
        if (!set) { if (trace) trace->Unknown(); continue; }
        if (!stable) EnsureSetRegionCurrent(set);  // 长寿命 set 跨帧护栏（见声明注释）
        d3d12::D3D12DescriptorSetLayout* layout = GetDescriptorSetLayout(set->GetLayout());
        if (!layout) {
            if (stable) rejectWrite("unresolved write layout");
            if (trace) trace->Unknown();
            continue;
        }

        d3d12::D3D12DescriptorSetLayout::BindingClass info;
        // R12-B（2026-11-13，ShadowFilter 布局 b0 双声明根修的写入侧半边）：
        // 同 binding 号双声明（binding 0 = UBO 行 + SampledImage 行）按写入
        // 声明类型选行：UBO 写 → CBV 行（否则深度图 SRV 会覆盖 b0 的 CBV
        // 槽），图像写 → SRV/UAV 行。无匹配/Unknown 类型回退首匹配行
        // （无重复声明的布局单行即精确行——零行为变化）。
        {
            D3D12_DESCRIPTOR_RANGE_TYPE prefer;
            bool havePrefer = false;
            switch (write.descriptorType) {
                case DescriptorType::UniformBuffer:
                case DescriptorType::UniformBufferDynamic:
                    prefer = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
                    havePrefer = true;
                    break;
                case DescriptorType::StorageImage:
                case DescriptorType::StorageTexelBuffer:
                    prefer = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
                    havePrefer = true;
                    break;
                case DescriptorType::SampledImage:
                case DescriptorType::SampledDepthImage:
                case DescriptorType::InputAttachment:
                case DescriptorType::UniformTexelBuffer:
                case DescriptorType::StorageBuffer:
                    // StorageBuffer 先试 SRV（r11-A 图形/只读行）；RW 行由
                    // 回退首匹配取（同 binding 无 SRV 行时 typed 查询即失败）。
                    prefer = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                    havePrefer = true;
                    break;
                case DescriptorType::Sampler:
                case DescriptorType::CombinedImageSampler:
                case DescriptorType::Unknown:
                default:
                    break;  // sampler-only/未标型：维持首匹配原语义
            }
            if (stable && (write.descriptorType == DescriptorType::Sampler ||
                           write.descriptorType == DescriptorType::CombinedImageSampler)) {
                if (!layout->QueryBindingWithSampler(write.dstBinding, info)) {
                    rejectWrite("unresolved sampler binding");
                    return;
                }
            } else if (!(havePrefer
                  && layout->QueryBindingTyped(write.dstBinding, prefer, info))
                && !layout->QueryBinding(write.dstBinding, info)) {
                if (stable) rejectWrite("unresolved write binding");
                if (trace) trace->Unknown();
                continue;
            }
        }

        // R22-S1：sampler 写入的区间解析（内容级共享——每内容每槽一段）。
        // 以"本调用内该 set 全部 sampler 写入应用后的终态处方"解析：命中
        // 既有共享区间即复用，否则在当前槽物化一段并注册。触发条件与下方
        // 逐项分支的可达条件严格一致（buffer 路径优先——hasMain 且带
        // bufferInfo 的 write 不会落到 sampler 项）。解析失败（线性区耗尽，
        // 已留日志）= 本 write 的 sampler 项跳过。
        u32 samplerRangeBase = d3d12::D3D12DescriptorHeapManager::kInvalidSlot;
        using Source = d3d12::DescriptorSource;
        const auto fits = [&](const auto& row) {
            return d3d12::DescriptorSources::Fits(write.dstArrayElement, write.descriptorCount, row.count)
                && (!row.hasMain || d3d12::DescriptorSources::Fits(row.mainOffset, row.count, set->MainCount()))
                && (!row.hasSampler || d3d12::DescriptorSources::Fits(row.samplerOffset, row.count, set->SamplerCount()));
        };
        if (stable && (!fits(info) || !d3d12::DescriptorSources::Accepts(info.declared, write))) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] incompatible descriptor write set=" << write.dstSet
                << " binding=" << write.dstBinding << " declared=" << unsigned(info.declared)
                << " received=" << unsigned(write.descriptorType) << " count=" << write.descriptorCount;
            RejectTable("write exceeds binding or has wrong source");
            return;
        }
        if (info.hasSampler && write.imageInfo && !(info.hasMain && write.bufferInfo)) {
            if (stable) {
                for (u32 e = 0; e < write.descriptorCount; ++e) {
                    const auto handle = write.imageInfo[e].sampler;
                    const auto* sampler = GetSampler(handle);
                    if (!sampler || u64(handle) > ~u32(0)) { RejectTable("invalid sampler"); return; }
                    const u32 index = info.samplerOffset + write.dstArrayElement + e;
                    set->samplerSrcSlots_.data()[index] = sampler->Slot();
                    set->sources_.samplers[index] = {
                        samplerAllocator_.MakeHandle(static_cast<u32>(handle)), sampler->Slot(), Source::Kind::Sampler};
                }
            } else samplerRangeBase = ResolveSamplerRegionForWrite(set, writes, writeCount, w);
        }

        // R14（2026-11-16，compute 根签名 t/u 覆盖根修的写入侧半边）：把
        // "一行（BindingClass）的逐元素写入"抽成本地 lambda，自然行与孪生行
        // 各调一次。孪生行 = Initialize 按 GLSL 实际访问方向合成的对侧字母行
        //（族 A：StorageBuffer 声明 natural UAV + SRV 孪生——shader 经
        // ByteAddressBuffer t{N} 读；族 B：SampledImage 声明 natural SRV +
        // UAV 孪生——shader 经 RWTexture/RWByteAddressBuffer u{N} 写）。
        // 纹理源槽取 UavSlot() 时无 UAV 持久槽的纹理照旧 continue（死槽，
        // shader 不访问即合法）——与既有自然行行为同款。buffer 写入两字母
        // 视图（RAW SRV/UAV）恒可建。r12 双声明（两行均自然行）不进孪生
        // 配对——配对条件恰一侧 twin=true，语义与既有 per-write 声明类型
        // 选行（R12-B）正交。
        // Both halves must come from the same write and array element. Record the actual
        // shadow -> visible result, including skipped natural rows, before any log cap.
        const u64 request = trace ? trace->Request() : 0;
        auto note = [&](const auto& row, u32 e, bool image, bool written) {
            if (stable && !written) RejectTable("skipped main view");
            if (!trace) return;
            const u64 element = u64(write.dstArrayElement) + e;
            if (set->OwnerSlot() != currentFrameIndex_ ||
                set->OwnerEpoch() != descriptorHeaps_.SlotEpoch(currentFrameIndex_) ||
                (!written && row.mainType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV)) {
                trace->Unknown();
                return;
            }
            d3d12::twin_audit::View view{request, write.dstBinding, element, row.count, row.mainOffset + element,
                row.mainType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV, row.twin, image, written};
            view.cbv = row.mainType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
            trace->Write(write.dstSet, d3d12::twin_audit::Location(*set), view);
        };
        auto writeMainRow =
            [&](const d3d12::D3D12DescriptorSetLayout::BindingClass& rowInfo) {
            if (stable && !fits(rowInfo)) { RejectTable("paired view outside table"); return; }
            for (u32 e = 0; e < write.descriptorCount; ++e) {
                // --- 主段（CBV/SRV/UAV）---
            if (rowInfo.hasMain && write.bufferInfo) {
                const DescriptorBufferInfo& bi = write.bufferInfo[e];
                d3d12::D3D12Buffer* buffer = GetBuffer(bi.buffer);
                if (!buffer) {
                    if (stable) RejectTable("invalid buffer");
                    if (trace) trace->Unknown();
                    continue;
                }
                const u32 slot = set->BaseSlot() + rowInfo.mainOffset + write.dstArrayElement + e;
                // R19-4 断言布防：write 越出 set 区段/堆容量（dstArrayElement
                // 或 descriptorCount 超 layout 声明）时崩在此行——堆写入槽位
                // 无上界检查是本函数既有缺口（写越堆尾=CPU AV 于 D3D12 内部）。
                assert(slot < descriptorHeaps_.CbvSrvUavCapacity());
                // R13/T1 双写第一步：Create*View 落 shadow 堆（dst = shadow 槽）。
                auto dst = descriptorHeaps_.CbvSrvUavShadowCpuHandle(slot);
                if (stable) {
                    auto& src = set->sources_.main[slot - set->BaseSlot()];
                    if (src.kind != Source::Kind::Empty && src.kind != Source::Kind::Buffer) {
                        RejectTable("buffer assigned to image slot");
                        return;
                    }
                    if (src.slot == d3d12::D3D12DescriptorHeapManager::kInvalidSlot)
                        src.slot = descriptorHeaps_.bufferViewSources_.Alloc();
                    if (src.slot == d3d12::D3D12DescriptorHeapManager::kInvalidSlot) {
                        RejectTable("buffer view store exhausted");
                        return;
                    }
                    src.kind = Source::Kind::Buffer;
                    src.handle = bufferAllocator_.MakeHandle(static_cast<u32>(bi.buffer));
                    dst = descriptorHeaps_.CbvSrvUavLimboCpuHandle(src.slot);
                }
                // R17（run 43876024964 根修）：RAW SRV/UAV 的 NumElements 必须
                // 落在资源内。宿主 range=~0ull（VK_WHOLE_SIZE 约定）此前被
                // UINT 截断成 0xFFFFFFFF——对 400000B 的 visible_cluster_list
                // 造出"view 超出资源"的非法描述符，debug layer 在移除查询
                // drain 时点名（CreateShaderResourceView ... NumElements
                // (value = 4294967295) must be between 1 and 100000），实测
                // 触发设备移除 DXGI_ERROR_INVALID_CALL。钳位语义 = Vulkan 的
                // vkUpdateDescriptorSets 对 VK_WHOLE_SIZE 的处理（range 收敛
                // 到 buffer 剩余字节）。
                const u64 bufferAvail = buffer->GetBufferDesc().size > bi.offset
                                          ? buffer->GetBufferDesc().size - bi.offset
                                          : 0;
                const u64 viewBytes = (bi.range && bi.range < bufferAvail) ? bi.range
                                                                          : bufferAvail;
                // fail-soft 护栏：UAV 视图被跳过时不得镜像 shadow→visible
                //（该槽保留旧内容=死槽，shader 不访问即合法——同 R14 纹理
                // 孪生行"无 UAV 持久槽照旧 continue"口径）。
                if (stable && rowInfo.mainType != D3D12_DESCRIPTOR_RANGE_TYPE_CBV &&
                    !d3d12::DescriptorSources::RawRange(bi.offset, viewBytes)) {
                    RejectTable("invalid raw buffer range");
                    return;
                }
                bool viewWritten = true;
                switch (rowInfo.mainType) {
                    case D3D12_DESCRIPTOR_RANGE_TYPE_CBV: {
                        // CBV 尺寸须 256 倍数；BufferLocation 256 对齐（烘焙偏移）。
                        D3D12_CONSTANT_BUFFER_VIEW_DESC cbv{};
                        const auto address = buffer->GetGpuAddress();
                        const auto nativeWidth = buffer->GetNativeResource()->GetDesc().Width;
                        cbv.BufferLocation = address + bi.offset;
                        cbv.SizeInBytes = d3d12::ConstantBufferViewSize(
                            buffer->GetBufferDesc().size, nativeWidth, bi.offset, bi.range);
                        if (!cbv.SizeInBytes || !address || cbv.BufferLocation < address ||
                            cbv.BufferLocation % D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT != 0) {
                            PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Device] invalid CBV offset/range set="
                                << write.dstSet << " binding=" << write.dstBinding << " offset=" << bi.offset
                                << " range=" << bi.range << " size=" << buffer->GetBufferDesc().size
                                << " nativeWidth=" << nativeWidth << " address=" << address << std::endl;
                            viewWritten = false;
                            native->CreateConstantBufferView(nullptr, dst);
                            break;
                        }
                        // R45：CBV BufferLocation 审计（一次性）——R44 GPU copy
                        // readback 不可信后的交付链原料打点：VA=0（R39b 曾见纹理
                        // 全 0 现象，buffer 是否同症）即 shader 读零 → early-out
                        // 族恒零机制；顺带记录 SizeInBytes 超资源尾（M7 只垫了
                        // UPLOAD，DEFAULT 堆 Uniform 未对齐家族）。
                        {
                            static std::atomic<u32> s_cbvAuditCount{0};
                            if (s_cbvAuditCount.fetch_add(1, std::memory_order_relaxed) < 8) {
                                PRIMAL_LOG_STREAM(Info, "RHI")
                                    << "[D3D12_CBV] set=" << write.dstSet
                                    << " binding=" << write.dstBinding
                                    << " va=0x" << std::hex << cbv.BufferLocation
                                    << std::dec << " viewSize=" << cbv.SizeInBytes
                                    << " bufSize=" << buffer->GetBufferDesc().size
                                    << " nativeWidth=" << nativeWidth << " offset=" << bi.offset
                                    << " heapDefault="
                                    << (buffer->GetHeapType() == D3D12_HEAP_TYPE_DEFAULT ? 1 : 0)
                                    << " name='" << buffer->GetBufferDesc().name << "'"
                                    << std::endl;
                            }
                        }
                        native->CreateConstantBufferView(&cbv, dst);
                        break;
                    }
                    case D3D12_DESCRIPTOR_RANGE_TYPE_SRV: {
                        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
                        srv.Format = DXGI_FORMAT_R32_TYPELESS;
                        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                        srv.Buffer.FirstElement = bi.offset / 4;
                        srv.Buffer.NumElements = static_cast<UINT>(viewBytes / 4);
                        srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
                        native->CreateShaderResourceView(buffer->GetNativeResource(), &srv, dst);
                        break;
                    }
                    case D3D12_DESCRIPTOR_RANGE_TYPE_UAV: {
                        // R16 canary → R17 收紧为"实际标志"判据 + fail-soft：
                        // CreateUnorderedAccessView 的目标资源必须带
                        // ALLOW_UNORDERED_ACCESS。R16 版按堆类型判断漏掉了
                        // "DEFAULT 堆但无标志"类（快照 instance/clusterRef、
                        // placeholder meshlet/cluster_map——Static+无 storage
                        // 位；trace 只打 heapDefault 造成 heap=1 的误导）。
                        // 资源已建成无法现场补标志 → 跳过本次视图创建（孪生
                        // UAV 行 = 死槽，shader 经 t{N} 读即合法；自然 UAV 行
                        // 被跳过 = desc 缺 UA 位，canary 点名后补 desc——
                        // 同 R16 indirect_args 修法）。Error 级日志进程级封顶
                        // 32 条（无锁计数，免容器竞争）。
                        if (!buffer->HasUavFlag()) {
                            static std::atomic<u32> s_unflaggedUavReports{0};
                            if (s_unflaggedUavReports.fetch_add(1, std::memory_order_relaxed) < 32) {
                                PRIMAL_LOG_STREAM(Error, "RHI")
                                    << "[D3D12Device] UAV write skipped: buffer has no "
                                       "ALLOW_UNORDERED_ACCESS (dead twin slot; fix desc "
                                       "if shader writes u-reg): set="
                                    << write.dstSet << " binding=" << write.dstBinding
                                    << " size=" << buffer->GetBufferDesc().size
                                    << " heapDefault="
                                    << (buffer->GetHeapType() == D3D12_HEAP_TYPE_DEFAULT ? 1 : 0)
                                    << " name='" << buffer->GetBufferDesc().name << "'"
                                    << std::endl;
                            }
                            viewWritten = false;
                            break;
                        }
                        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
                        uav.Format = DXGI_FORMAT_R32_TYPELESS;
                        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                        uav.Buffer.FirstElement = bi.offset / 4;
                        uav.Buffer.NumElements = static_cast<UINT>(viewBytes / 4);
                        uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
                        // R17 trace 教训：CreateUnorderedAccessView 返回 void——
                        // 无 hr 可打（上轮"trace 缺 hr 字段"实为 API 无返回
                        // 值）。等价证据 = 调用后查 GetDeviceRemovedReason，
                        // removed=0x0 即本调用未杀死设备。
                        HRESULT removedAfterUav = S_OK;
                        native->CreateUnorderedAccessView(buffer->GetNativeResource(),
                                                          nullptr, &uav, dst);
                        if (ApiTraceEnabled()) removedAfterUav = native->GetDeviceRemovedReason();
                        if (ApiTraceEnabled()) {
                            PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
                                << "[D3D12ApiTrace] CreateUnorderedAccessView"
                                << " set=" << write.dstSet
                                << " binding=" << write.dstBinding
                                << " elem=" << e
                                << " size=" << buffer->GetBufferDesc().size
                                << " uavFlagged=" << (buffer->HasUavFlag() ? 1 : 0)
                                << " firstElem=" << uav.Buffer.FirstElement
                                << " numElems=" << uav.Buffer.NumElements
                                << " removedAfter=0x" << std::hex
                                << static_cast<unsigned long>(removedAfterUav) << std::dec
                                << " name='" << buffer->GetBufferDesc().name << "'"
                                << std::endl;
                        }
                        break;
                    }
                    default: break;
                }
                // 双写第二步：shadow → visible 同槽（ClassifyBinding 只产
                // CBV/SRV/UAV 三值，default 分支不可达；三分支统一在此镜像）。
                // fail-soft 跳过的 UAV 槽不镜像（死槽保留旧内容）。
                if (viewWritten && !stable) descriptorHeaps_.CopyCbvSrvUavShadowToVisible(slot);
                note(rowInfo, e, false, viewWritten);
            }
            // --- 图像/sampler 段（拷贝现成描述符——纹理创建时已建 SRV/UAV）---
            else if (write.imageInfo) {
                const DescriptorImageInfo& ii = write.imageInfo[e];
                if (rowInfo.hasMain) {
                    d3d12::D3D12Texture* texture = GetTexture(ii.imageView);
                    const u32 kindBase = rowInfo.mainType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV ? 0u : 2u;
                    if (!texture) {
                        if (stable) RejectTable("invalid image");
                        if (trace) trace->Unknown();
                        // R29/R30：此处此前静默 continue——imageInfo 句柄解析失败
                        // 是"输出恒零"家族（TAA/shadow imageStore 链）的候选死因
                        // 之一；(set,binding,kind) 去重点名（init 期孪生行合法
                        // 跳过不再淹没帧期信号）。
                        if (!skipSeenOrRecord(write.dstSet, write.dstBinding, kindBase)) {
                            PRIMAL_LOG_STREAM(Error, "RHI")
                                << "[D3D12Device] image desc write skipped: texture "
                                   "handle unresolved: set="
                                << write.dstSet << " binding=" << write.dstBinding
                                << " kind=" << (kindBase == 0u ? "uav" : "srv")
                                << " twin=" << (rowInfo.twin ? 1 : 0)
                                << " imageView=" << ii.imageView << std::endl;
                        }
                        continue;
                    }
                    const u32 srcSlot = rowInfo.mainType == D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                        ? texture->UavSlot() : texture->SrvSlot();
                    if (srcSlot == d3d12::D3D12Texture::kInvalidDescriptorSlot) {
                        note(rowInfo, e, true, false);
                        // R29/R30：同上——纹理无持久 SRV/UAV 槽（desc 缺 usage
                        // 位）时此分支静默丢弃描述符写入，输出纹理恒零。
                        if (!skipSeenOrRecord(write.dstSet, write.dstBinding, kindBase + 1u)) {
                            PRIMAL_LOG_STREAM(Error, "RHI")
                                << "[D3D12Device] image desc write skipped: texture has no "
                                << (kindBase == 0u ? "UAV" : "SRV")
                                << " slot: set=" << write.dstSet
                                << " binding=" << write.dstBinding
                                << " twin=" << (rowInfo.twin ? 1 : 0)
                                << " texId=" << ii.imageView
                                << " name='" << texture->GetTextureDesc().name << "'"
                                << " usage=" << static_cast<u32>(texture->GetTextureDesc().usage)
                                << std::endl;
                        }
                        continue;
                    }
                    const u32 dstSlot = set->BaseSlot() + rowInfo.mainOffset
                                        + write.dstArrayElement + e;
                    // R20-B 埋点（PRIMAL_D3D12_UPLOAD_TRACE 同门）：纹理 SRV
                    // 持久槽→set 槽复制日志——宿主 albedo 材质集写入证据；
                    // 十九测黑帧（硬件 M1，无 validation error=状态合法而
                    // 数据未到位）的描述符错位排查用（mipgen 临时 SRV 槽在
                    // D3D12CommandBuffer/D3D12MipGen 域——R20-A 线采集）。
                    if (EnvFlag("PRIMAL_D3D12_UPLOAD_TRACE")) {
                        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
                            << "[D3D12Device] desc write: texId=" << ii.imageView
                            << " srcSlot=" << srcSlot << " -> dstSlot=" << dstSlot
                            << " set=" << write.dstSet
                            << " binding=" << write.dstBinding << std::endl;
                    }
                    assert(dstSlot < descriptorHeaps_.CbvSrvUavCapacity());  // R19-4 断言布防（同上）
                    // R13/T1 双写：源读纹理持久槽的 shadow 副本（原实现读
                    // visible 堆 = #654），先落 shadow(dst) 再镜像 visible(dst)。
                    if (stable) {
                        auto& src = set->sources_.main[dstSlot - set->BaseSlot()];
                        const auto kind = kindBase == 0 ? Source::Kind::TextureUav : Source::Kind::TextureSrv;
                        if (src.kind != Source::Kind::Empty && src.kind != kind) {
                            RejectTable("wrong image view type");
                            return;
                        }
                        src = {ii.imageView, srcSlot, kind};
                    } else {
                        native->CopyDescriptorsSimple(
                            1, descriptorHeaps_.CbvSrvUavShadowCpuHandle(dstSlot),
                            descriptorHeaps_.CbvSrvUavShadowCpuHandle(srcSlot),
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                        descriptorHeaps_.CopyCbvSrvUavShadowToVisible(dstSlot);
                    }
                    note(rowInfo, e, true, true);
                }
                if (rowInfo.hasSampler) {
                    // R22-S1：无逐项动作——sampler 区间内容已由写入级解析
                    // 保证（MaterializeSamplerRange 按终态处方一次物化，或
                    // 命中既有共享区间；共享区段只被物化写一次，杜绝逐项
                    // 写入踩共享段）。处方也在解析时落定
                    //（ResolveSamplerRegionForWrite），本分支保留仅为显式
                    // 标注 CombinedImageSampler 的 sampler 半边归属。
                    (void)samplerRangeBase;
                }
            }
        }
        };
        writeMainRow(info);
        // R14：孪生配对写入。写入行是自然行 → 找同 binding 的 twin 行；写入
        // 行本身是 twin（StorageBuffer 写入的 SRV 优先命中孪生行时）→ 回写
        // 自然行。r12 双声明（两行皆自然行）两侧都不满足 twin 条件 → 零行为
        // 变化。
        if (info.hasMain) {
            d3d12::D3D12DescriptorSetLayout::BindingClass complement;
            bool hasComplement = false;
            if (!info.twin) {
                hasComplement = layout->QueryBindingTwin(write.dstBinding,
                                                         info.mainType, complement)
                                && complement.hasMain;
            } else {
                const D3D12_DESCRIPTOR_RANGE_TYPE naturalType =
                    info.mainType == D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                        ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                        : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                hasComplement =
                    layout->QueryBindingTyped(write.dstBinding, naturalType, complement)
                    && complement.hasMain && !complement.twin;
            }
            if (hasComplement) writeMainRow(complement);
        }
    }
}

// ============================================================================
// 上传路径（staging 环；帧内排队 / 帧外阻塞）
// ============================================================================

bool D3D12Device::UploadBufferDataViaRing(ID3D12Resource* dst, const void* data,
                                          u64 size, u64 dstOffset) {
    const bool recording = IsFrameRecording();
    // Several legacy mesh upload callers can only log errors. A partial
    // upload must also stop their command list from reaching the queue.
    const auto reject = [&]() {
        if (recording) uploadRing_.failed_ = true;
        return false;
    };
    if (!dst || !data || !size) return reject();
    d3d12::D3D12UploadRing::Allocation alloc = uploadRing_.Allocate(size);
    if (alloc.overflow) {
        // 容量耗尽：排干在飞后重试一次（Vulkan/Metal 同款约定）。
        if (!uploadRing_.FlushBlocking()) return reject();
        alloc = uploadRing_.Allocate(size);
        if (alloc.overflow) {
            // R20-B：上传失败不再静默——调用方（如 RenderMesh::Create）可能
            // 不查返回值，缓冲保持未初始化显存即黑资源/垃圾图元。
            PRIMAL_LOG_STREAM(Error, "RHI")
                << "[D3D12Device] ring upload FAILED (buffer): size=" << size
                << " dstOffset=" << dstOffset << " (single shot > slot capacity?)"
                << std::endl;
            return reject();
        }
    }
    std::memcpy(alloc.cpuPtr, data, size);
    if (recording) {
        if (!uploadRing_.RecordBufferCopy(alloc, dst, dstOffset, size)) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[D3D12Upload] failed to record DEFAULT buffer copy";
            return reject();
        }
    } else {
        uploadRing_.QueueCopyBuffer(alloc, dst, dstOffset, size);
    }
    if (EnvFlag("PRIMAL_D3D12_UPLOAD_TRACE")) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12Device] ring upload (buffer): size=" << size
            << " dstOffset=" << dstOffset << " stagingOffset=" << alloc.offset
            << (recording ? " [frame-queued]" : " [blocking]") << std::endl;
    }
    return recording || uploadRing_.FlushBlocking();
}

bool D3D12Device::UploadTextureDataViaRing(ID3D12Resource* texture, ResourceHandle textureId,
                                           DataFormat format, u32 mipLevels,
                                           const void* data, u64 size,
                                           const TextureRegionUpdate& region) {
    if (!texture || !data || size == 0) return false;
    const u64 texelBytes = BytesPerTexel(format);
    if (texelBytes == 0) return false;

    // 区域级 upload 布局（RowPitch = align(区域宽×texel, 256)）。
    const d3d12::D3D12UploadRing::TextureUploadLayout layout =
        d3d12::D3D12UploadRing::ComputeRegionLayout(
            d3d12::ToDxgiFormat(format), static_cast<u32>(texelBytes),
            region.width, region.height, region.depth, 0);
    // 源尺寸语义 = 紧密行主序 blob（每层 width×texel×height 紧凑，与
    // D3D12Texture::updateRegion 的 expected 式、Vulkan/Metal updateRegion
    // 的 tightly-packed 契约一致）：size ≥ width×texel×height×depth 即合法。
    // 旧校验 size < layout.totalBytes（padded footprint 需求）把合法紧凑源
    // 误拒——十九测可选 mipgen 四组合全灭即此（8×8 RGBA8 紧凑 256B <
    // footprint 需求 1824B；#869 宿主半边，R19-1 改走 UpdateTextureRegion
    // 后暴露）。staging 分配仍按 totalBytes（footprint 语义，R19-2 §28-2
    // 已补 512 对齐），紧凑源在下方逐行展开进 padded 布局。
    const u64 srcRowBytes = u64(region.width) * texelBytes;
    const u64 srcSliceBytes = srcRowBytes * region.height;
    const u64 minCompactBytes = srcSliceBytes * region.depth;
    if (layout.totalBytes == 0 || size < minCompactBytes) {
        PRIMAL_LOG_STREAM(Error, "RHI")
            << "[D3D12Device] texture region upload rejected: size " << size
            << "B < tight-source minimum " << minCompactBytes << "B (region "
            << region.width << "x" << region.height << "x" << region.depth
            << " x " << texelBytes << "B/texel; staging footprint "
            << layout.totalBytes << "B @ RowPitch " << layout.rowPitch << ")"
            << std::endl;
        return false;
    }

    // 纹理 staging 分配尺寸=footprint 语义（totalBytes 含行距 padding），
    // 对齐=512（D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT——footprint.Offset
    // 硬性要求；R19-2 前默认 256，第二笔纹理分配可落 256 奇数倍偏移）。
    // buffer staging（UploadBufferDataViaRing）维持默认 256 不受影响。
    d3d12::D3D12UploadRing::Allocation alloc =
        uploadRing_.Allocate(layout.totalBytes,
                             d3d12::D3D12UploadRing::TEXTURE_STAGING_ALIGNMENT);
    if (alloc.overflow) {
        if (!uploadRing_.FlushBlocking()) return false;
        alloc = uploadRing_.Allocate(
            layout.totalBytes,
            d3d12::D3D12UploadRing::TEXTURE_STAGING_ALIGNMENT);
        if (alloc.overflow) {
            // R20-B：上传失败不再静默（同 UploadBufferDataViaRing）。
            PRIMAL_LOG_STREAM(Error, "RHI")
                << "[D3D12Device] ring upload FAILED (texture): totalBytes="
                << layout.totalBytes << " region=" << region.width << "x"
                << region.height << "x" << region.depth << " mip=" << region.mipLevel
                << std::endl;
            return false;
        }
    }
    // 紧密行主序源 → footprint 行距布局（逐行拷贝；末行无 padding）。
    // M7 F7-7 静态终审修复：原实现只拷 depth 第 0 层——region.depth>1（M6
    // GI 3D 体积上传）时 staging 第 1..N-1 层保留上一轮脏数据，经
    // CopyTextureRegion 的全深度 BOX 上传到纹理即垃圾值。源布局=紧密深度
    // 平面（每层 w×texel×h 紧凑，与 updateRegion 的 expected 尺寸式一致）。
    // srcRowBytes/srcSliceBytes 已随上方紧凑源校验上移定义（源 stride=紧凑
    // 行字节，dst stride=layout.rowPitch——stride 不等即依赖此逐行展开）。
    u8* dstPtr = static_cast<u8*>(alloc.cpuPtr);
    const u8* srcPtr = static_cast<const u8*>(data);
    for (u32 z = 0; z < region.depth; ++z) {
        u8* dstSlice = dstPtr + u64(z) * layout.rowPitch * region.height;
        const u8* srcSlice = srcPtr + u64(z) * srcSliceBytes;
        for (u32 y = 0; y < region.height; ++y) {
            std::memcpy(dstSlice + y * layout.rowPitch, srcSlice + y * srcRowBytes,
                        srcRowBytes);
        }
    }

    const u32 subresource = region.mipLevel + mipLevels * region.baseArrayLayer;
    // 拷贝后回置 ShaderResource（采样主路径；调用方 InsertBarrier 可再转）。
    uploadRing_.QueueCopyTexture(alloc, texture, textureId, subresource,
                                 layout.footprint, region.offsetX, region.offsetY,
                                 region.offsetZ, region.width, region.height,
                                 region.depth, ResourceState::ShaderResource);
    if (EnvFlag("PRIMAL_D3D12_UPLOAD_TRACE")) {
        PRIMAL_LOG_STREAM(Info, "RHI.D3D12")
            << "[D3D12Device] ring upload (texture): texId=" << textureId
            << " subresource=" << subresource << " totalBytes=" << layout.totalBytes
            << " stagingOffset=" << alloc.offset
            << (IsFrameRecording() ? " [frame-queued]" : " [blocking]") << std::endl;
    }
    if (!IsFrameRecording()) {
        if (!uploadRing_.FlushBlocking()) return false;
    }
    return true;
}

// ============================================================================
// ODR-bypass 虚接口（RHIDeviceBase）
// ============================================================================

bool D3D12Device::UpdateBufferData(ResourceHandle handle, const void* data, u64 size,
                                   u64 offset) {
    d3d12::D3D12Buffer* buffer = GetBuffer(handle);
    if (!buffer) return false;
    return buffer->UpdateData(data, size, offset);
}

bool D3D12Device::UpdateTextureRegion(ResourceHandle texture, const void* data, u64 size,
                                      const TextureRegionUpdate& region) {
    d3d12::D3D12Texture* tex = GetTexture(texture);
    if (!tex) return false;
    return tex->updateRegion(data, size, region);
}

} // namespace primal::graphics::rhi

#endif // defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

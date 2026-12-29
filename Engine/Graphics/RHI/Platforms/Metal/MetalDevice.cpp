/**
 * @file MetalDevice.cpp
 * @brief MetalDevice 实现
 * @author GameEngine VulkanCPP Team
 * @date 2026-01-06
 * @version 0.1.0
 */

#include "MetalDevice.h"
#include "MetalBuffer.h"
#include "MetalTexture.h"
#include "MetalCommandBuffer.h"
#include "MetalPipeline.h"
#include "MetalShader.h"
#include "MetalSampler.h"
#include "MetalDescriptorSet.h"
#include "MetalSwapChain.h"
#include "MetalQuery.h"
#include "MetalSync.h"
#include "MetalRenderPass.h"
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <TargetConditionals.h>
#include "../NativeGpuAdapterKind.h"
#include <dispatch/dispatch.h>
#include "Engine/Common/CoreLogStream.h"
#include "Graphics/RenderGraph/RHICaptureBridge.h"

namespace primal::graphics::rhicapture {
namespace {
bool ResolveTextureMetal(rhi::RHIDeviceBase& base, rhi::ResourceHandle handle, TextureResolve& out) {
    if (base.GetPlatform() != rhi::RHIPlatform::Metal) return false;
    auto& device = static_cast<rhi::MetalDevice&>(base);
    auto* texture = device.GetTexture(handle);
    if (!texture) return false;
    out.isTexture = true;
    out.hasNativeImage = texture->GetNativeTexture() != nullptr;
    out.desc = texture->GetTextureDesc();
    base.GetTextureSize(handle, out.width, out.height);
    return true;
}
const bool kMetalTextureResolverRegistered =
    (RegisterTextureResolver(rhi::RHIPlatform::Metal, &ResolveTextureMetal), true);
} // namespace
} // namespace primal::graphics::rhicapture

namespace primal::graphics::rhi {

MetalDevice::MetalDevice(const DeviceDesc& desc, MTL::Device* external_device)
    : RHIDevice(desc), mtlDevice_(nullptr) {
    if (external_device) {
        mtlDevice_ = external_device->retain();
    }
}

MetalDevice::~MetalDevice() {
    Shutdown();
}

bool MetalDevice::initializeImpl() {
    if (!mtlDevice_) {
        mtlDevice_ = MTL::CreateSystemDefaultDevice();
        if (!mtlDevice_) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[Metal] Failed to create system default device." << std::endl;
            return false;
        }
        ownsNativeDevice_ = true;
    }

    graphicsQueue_ = mtlDevice_->newCommandQueue();
    if (!graphicsQueue_) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[Metal] Failed to create graphics command queue." << std::endl;
        if (ownsNativeDevice_) {
            mtlDevice_->release();
            ownsNativeDevice_ = false;
        }
        mtlDevice_ = nullptr;
        return false;
    }
    
    // 简单起见，所有队列都创建。在实际引擎中可能根据需求延迟创建或复用。
    computeQueue_ = mtlDevice_->newCommandQueue();
    transferQueue_ = mtlDevice_->newCommandQueue();

    initializeMemoryPool();

    // Initialize per-frame staging allocator (eliminates waitUntilCompleted from
    // Private-storage upload slow paths). 池容量显式写死（2026-12-09：默认实参
    // 版 16→64MB 后运行时仍见 16MB——默认实参链路存疑，改为调用点显式值 +
    // Initialize 内打印实际容量以便核验）。
    stagingAllocator_.Initialize(mtlDevice_, transferQueue_,
                                 64ULL * 1024ULL * 1024ULL);

    // Detect MTL4 / neural-rendering availability (placeholder — no resources allocated)
    neuralWrapper_.Initialize(mtlDevice_);

    // 预分配资源以避免多线程扩容导致指针失效
    // 尤其是 CommandBuffer，在多线程渲染中非常关键
    // 同时分配其他资源以防止 Resize 导致的指针失效 (因为 ResourceManager 缓存了指针)
    commandBufferAllocator_.Reserve(256);
    bufferAllocator_.Reserve(1024);
    textureAllocator_.Reserve(512);
    pipelineAllocator_.Reserve(256);
    descriptorSetAllocator_.Reserve(1024);
    descriptorSetLayoutAllocator_.Reserve(128);
    pipelineLayoutAllocator_.Reserve(128);
    shaderAllocator_.Reserve(256);
    samplerAllocator_.Reserve(64);
    renderPassAllocator_.Reserve(64);
    syncAllocator_.Reserve(64);
    queryPoolAllocator_.Reserve(16);

    PRIMAL_LOG_STREAM(Info, "RHI") << "[MetalDevice] Allocators reserved. Buffers: 1024, Textures: 512" << std::endl;

    return true;
}

void MetalDevice::shutdownImpl() {
    gc_.Shutdown();

    commandBufferAllocator_.Shutdown();
    bufferAllocator_.Shutdown();
    textureAllocator_.Shutdown();
    syncAllocator_.Shutdown();
    queryPoolAllocator_.Shutdown();
    shaderAllocator_.Shutdown();
    pipelineAllocator_.Shutdown();
    pipelineLayoutAllocator_.Shutdown();
    samplerAllocator_.Shutdown();
    descriptorSetLayoutAllocator_.Shutdown();
    descriptorSetAllocator_.Shutdown();

    // 再次清理 GC，处理 Allocator Shutdown 产生的新垃圾
    gc_.Shutdown();

    shutdownMemoryPool();

    // Shutdown staging allocator before queues are released (it references transferQueue_)
    stagingAllocator_.Shutdown();

    // Neural wrapper is detect-only — shutdown is a no-op, but call for symmetry
    neuralWrapper_.Shutdown();

    if (depthRectClearDepthState_) {
        depthRectClearDepthState_->release();
        depthRectClearDepthState_ = nullptr;
    }
    if (depthRectClearPipeline_) {
        depthRectClearPipeline_->release();
        depthRectClearPipeline_ = nullptr;
    }
    if (transferQueue_) {
        transferQueue_->release();
        transferQueue_ = nullptr;
    }
    if (computeQueue_) {
        computeQueue_->release();
        computeQueue_ = nullptr;
    }
    if (graphicsQueue_) {
        graphicsQueue_->release();
        graphicsQueue_ = nullptr;
    }
    if (mtlDevice_) {
        if (ownsNativeDevice_) {
            mtlDevice_->release();
        }
        mtlDevice_ = nullptr;
    }
    ownsNativeDevice_ = false;
}

// 辅助函数：将 DataFormat 转换为 MTLPixelFormat
static MTL::PixelFormat ToMTLPixelFormat(DataFormat format) {
    switch (format) {
        case DataFormat::R8_UNorm: return MTL::PixelFormatR8Unorm;
        case DataFormat::R8_SNorm: return MTL::PixelFormatR8Snorm;
        case DataFormat::R8_UInt: return MTL::PixelFormatR8Uint;
        case DataFormat::R8_SInt: return MTL::PixelFormatR8Sint;
        
        case DataFormat::R16_UNorm: return MTL::PixelFormatR16Unorm;
        case DataFormat::R16_SNorm: return MTL::PixelFormatR16Snorm;
        case DataFormat::R16_UInt: return MTL::PixelFormatR16Uint;
        case DataFormat::R16_SInt: return MTL::PixelFormatR16Sint;
        case DataFormat::R16_Float: return MTL::PixelFormatR16Float;
        
        case DataFormat::RG8_UNorm: return MTL::PixelFormatRG8Unorm;
        case DataFormat::RG8_SNorm: return MTL::PixelFormatRG8Snorm;
        case DataFormat::RG8_UInt: return MTL::PixelFormatRG8Uint;
        case DataFormat::RG8_SInt: return MTL::PixelFormatRG8Sint;
        
        case DataFormat::R32_UNorm: return MTL::PixelFormatR32Float; 
        case DataFormat::R32_SNorm: return MTL::PixelFormatR32Float; 
        case DataFormat::R32_UInt: return MTL::PixelFormatR32Uint;
        case DataFormat::R32_SInt: return MTL::PixelFormatR32Sint;
        case DataFormat::R32_Float: return MTL::PixelFormatR32Float;
        
        case DataFormat::RG16_UNorm: return MTL::PixelFormatRG16Unorm;
        case DataFormat::RG16_SNorm: return MTL::PixelFormatRG16Snorm;
        case DataFormat::RG16_UInt: return MTL::PixelFormatRG16Uint;
        case DataFormat::RG16_SInt: return MTL::PixelFormatRG16Sint;
        case DataFormat::RG16_Float: return MTL::PixelFormatRG16Float;
        
        case DataFormat::RG8B8A8_UNorm: return MTL::PixelFormatRGBA8Unorm;
        case DataFormat::RG8B8A8_SNorm: return MTL::PixelFormatRGBA8Snorm;
        case DataFormat::RG8B8A8_UInt: return MTL::PixelFormatRGBA8Uint;
        case DataFormat::RG8B8A8_SInt: return MTL::PixelFormatRGBA8Sint;
        
        case DataFormat::BGRA8_UNorm: return MTL::PixelFormatBGRA8Unorm;
        
        case DataFormat::RGBA8_UNorm: return MTL::PixelFormatRGBA8Unorm;
        case DataFormat::RGBA8_SNorm: return MTL::PixelFormatRGBA8Snorm;
        case DataFormat::RGBA8_UInt: return MTL::PixelFormatRGBA8Uint;
        case DataFormat::RGBA8_SInt: return MTL::PixelFormatRGBA8Sint;
        case DataFormat::RGBA8_sRGB: return MTL::PixelFormatRGBA8Unorm_sRGB;

        
        case DataFormat::RG32_UNorm: return MTL::PixelFormatRG32Float;
        case DataFormat::RG32_SNorm: return MTL::PixelFormatRG32Float;
        case DataFormat::RG32_UInt: return MTL::PixelFormatRG32Uint;
        case DataFormat::RG32_SInt: return MTL::PixelFormatRG32Sint;
        case DataFormat::RG32_Float: return MTL::PixelFormatRG32Float;
        
        case DataFormat::RGBA16_UNorm: return MTL::PixelFormatRGBA16Unorm;
        case DataFormat::RGBA16_SNorm: return MTL::PixelFormatRGBA16Snorm;
        case DataFormat::RGBA16_UInt: return MTL::PixelFormatRGBA16Uint;
        case DataFormat::RGBA16_SInt: return MTL::PixelFormatRGBA16Sint;
        case DataFormat::RGBA16_Float: return MTL::PixelFormatRGBA16Float;
        
        case DataFormat::RGBA32_UNorm: return MTL::PixelFormatRGBA32Float;
        case DataFormat::RGBA32_SNorm: return MTL::PixelFormatRGBA32Float;
        case DataFormat::RGBA32_UInt: return MTL::PixelFormatRGBA32Uint;
        case DataFormat::RGBA32_SInt: return MTL::PixelFormatRGBA32Sint;
        case DataFormat::RGBA32_Float: return MTL::PixelFormatRGBA32Float;
        
        case DataFormat::D16_UNorm: return MTL::PixelFormatDepth16Unorm;
        case DataFormat::D32_Float: return MTL::PixelFormatDepth32Float;
        case DataFormat::D24_UNorm_S8_UInt: return MTL::PixelFormatDepth24Unorm_Stencil8;
        case DataFormat::D32_Float_S8X24_UInt: return MTL::PixelFormatDepth32Float_Stencil8;

        // VT M0.8: ASTC(Apple GPU 原生;离散 Mac 无 — queryDeviceInfo 的
        // supportsASTC 依据 GPU family 判定,烘焙管线据此选择数据段)
        case DataFormat::ASTC_4x4_UNorm: return MTL::PixelFormatASTC_4x4_LDR;
        case DataFormat::ASTC_4x4_sRGB: return MTL::PixelFormatASTC_4x4_sRGB;
        case DataFormat::ASTC_6x6_UNorm: return MTL::PixelFormatASTC_6x6_LDR;
        case DataFormat::ASTC_6x6_sRGB: return MTL::PixelFormatASTC_6x6_sRGB;
        case DataFormat::ASTC_8x8_UNorm: return MTL::PixelFormatASTC_8x8_LDR;
        case DataFormat::ASTC_8x8_sRGB: return MTL::PixelFormatASTC_8x8_sRGB;

        default: return MTL::PixelFormatInvalid;
    }
}

// 辅助函数：将 TextureType 转换为 MTLTextureType
static MTL::TextureType ToMTLTextureType(TextureType type) {
    switch (type) {
        case TextureType::Texture1D: return MTL::TextureType1D;
        case TextureType::Texture2D: return MTL::TextureType2D;
        case TextureType::Texture3D: return MTL::TextureType3D;
        case TextureType::TextureCube: return MTL::TextureTypeCube;
        case TextureType::Texture1DArray: return MTL::TextureType1DArray;
        case TextureType::Texture2DArray: return MTL::TextureType2DArray;
        case TextureType::TextureCubeArray: return MTL::TextureTypeCubeArray;
        default: return MTL::TextureType2D;
    }
}

void MetalDevice::waitIdleImpl() const { (void)WaitIdleConfirmed(); }

bool MetalDevice::WaitIdleConfirmed() const {
    const auto waitQueue = [](MTL::CommandQueue* queue) {
        if (!queue) return true; // optional queue
        auto* marker = queue->commandBuffer();
        if (!marker) return false;
        marker->commit();
        marker->waitUntilCompleted();
        return marker->status() == MTL::CommandBufferStatusCompleted;
    };
    const bool graphics = graphicsQueue_ && waitQueue(graphicsQueue_);
    const bool compute = waitQueue(computeQueue_);
    const bool transfer = waitQueue(transferQueue_);
    return graphics && compute && transfer;
}

void MetalDevice::beginFrameImpl() {
    // Rotate staging pool to the next frame slot. RenderSystem has already
    // waited on the per-frame fence for frame N-FRAME_COUNT, so the pool we're
    // about to reclaim is GPU-safe to overwrite.
    stagingAllocator_.BeginFrame();

    // R1/T0.13: deferred slot release — freed allocator slots stay reserved
    // for kDeferredFreeLag frames so in-flight frames cannot alias a live
    // ResourceHandle to a newly allocated object (C1-H2).
    //
    // DEFAULT OFF (opt-in via PRIMAL_DEFERRED_FREE=1): deferral keeps freed
    // slots alive across frames, which collides with an unresolved
    // MetalCommandBuffer lifetime assumption — frame 1 SEGV with a zeroed
    // vtable at GPUCullingPipeline::Execute's MemoryBarrier (bisected to this
    // tick, reproducible on clean builds). The complete fix is the
    // ResourceHandle generation counter (ABI change) planned for M1.
    static const bool deferredFreeEnabled =
        std::getenv("PRIMAL_DEFERRED_FREE") != nullptr;
    if (!deferredFreeEnabled) return;
    const u64 deferredFrame = ++deferred_frame_counter_;
    bufferAllocator_.TickDeferredRelease(deferredFrame);
    textureAllocator_.TickDeferredRelease(deferredFrame);
    commandBufferAllocator_.TickDeferredRelease(deferredFrame);
}

void MetalDevice::endFrameImpl() {
    currentFrameIndex_ = (currentFrameIndex_ + 1) % desc_.maxFramesInFlight;
}

void MetalDevice::presentImpl() {
    // 呈现逻辑
}

void MetalDevice::queryDeviceInfo(DeviceInfo& info) {
    info.adapterKind = AdapterKind::Unknown;
    if (!mtlDevice_) return;
    
    info.platform = RHIPlatform::Metal;
    info.adapterKind = NativeGpuAdapterKind();
    
    NS::String* name = mtlDevice_->name();
    if (name) {
        strncpy(info.deviceName, name->utf8String(), sizeof(info.deviceName) - 1);
    }
    
    // 获取当前已分配显存大小
    // 注意：Metal API 并不直接提供"总显存"，currentAllocatedSize返回的是当前应用已使用的显存
    // 这里仅作为示例
    info.dedicatedVideoMemory = mtlDevice_->currentAllocatedSize();
    
    // Metal 3 check (Apple7 family)
    if (mtlDevice_->supportsFamily(MTL::GPUFamilyApple7)) {
        info.supportsRayTracing = true;
        info.supportsMeshShaders = true;
    }

    // VT M0.8: ASTC LDR 全系在 Apple GPU family(A8 起)可用;
    // 离散 GPU(AMD/Intel Mac,仅支持 Mac family)不支持 — 以 Apple2 family 判定。
    info.supportsASTC = mtlDevice_->supportsFamily(MTL::GPUFamilyApple2);

    // 设置一些合理的默认值
    info.maxTexture2DSize = 16384;
    info.maxTexture3DSize = 2048;
    info.maxRenderTargets = 8;
}

u32 MetalDevice::getCurrentFrameIndexImpl() const {
    return currentFrameIndex_;
}

MetalBuffer* MetalDevice::GetBuffer(ResourceHandle handle) {
    return bufferAllocator_.Get(static_cast<u32>(handle));
}

bool MetalDevice::GetBufferByteSize(ResourceHandle handle, u64& bytes) {
    if (handle==handles::INVALID_RESOURCE) { bytes=0; return false; }
    auto* buffer=GetBuffer(handle);
    auto* native=buffer ? buffer->GetNativeBuffer() : nullptr;
    bytes=native ? native->length() : 0;
    return bytes!=0;
}

DataFormat MetalDevice::GetTextureFormat(ResourceHandle texture) {
    auto* tex = GetTexture(texture);
    return (tex && tex->GetNativeTexture()) ? tex->GetTextureDesc().format : DataFormat::Unknown;
}

bool MetalDevice::SupportsTexture3DLinearFiltering(DataFormat format) const {
    if (!mtlDevice_) return false;
    return format == DataFormat::R16_Float || format == DataFormat::R16_UNorm ||
           format == DataFormat::RGBA16_Float || format == DataFormat::RGBA8_UNorm;
}

bool MetalDevice::SupportsTexture3DStorageFormat(DataFormat format) const {
    if (!mtlDevice_) return false;
    return format == DataFormat::R32_Float || format == DataFormat::R16_Float;
}

bool MetalDevice::UpdateBufferData(ResourceHandle handle, const void* data, u64 size, u64 offset) {
    MetalBuffer* buffer = GetBuffer(handle);
    if (!buffer || !data || size == 0) return false;
    return buffer->updateDataImpl(data, size, offset);
}

// VT M0.7: 子区域上传 — 同 ODR-bypass 理由走 device-local 查表
bool MetalDevice::UpdateTextureRegion(ResourceHandle handle, const void* data, u64 size,
                                       const TextureRegionUpdate& region) {
    MetalTexture* texture = GetTexture(handle);
    if (!texture || !data || size == 0) return false;
    return texture->updateRegion(data, size, region);
}

MetalTexture* MetalDevice::GetTexture(ResourceHandle handle) {
    return textureAllocator_.Get(static_cast<u32>(handle));
}

MTL::Texture* MetalDevice::GetNullTextureFallback() {
    if (!nullTexFallback_) {
        auto* desc = MTL::TextureDescriptor::alloc()->init();
        desc->setTextureType(MTL::TextureType2D);
        desc->setPixelFormat(MTL::PixelFormatRGBA8Unorm);
        desc->setWidth(1);
        desc->setHeight(1);
        desc->setDepth(1);
        desc->setUsage(MTL::TextureUsageShaderRead);
        // Shared：CPU 写初值需要（Private 不允许 replaceRegion）；
        // Apple Silicon 统一内存下 Shared 纹理合法。
        desc->setStorageMode(MTL::StorageModeShared);
        nullTexFallback_ = mtlDevice_->newTexture(desc);
        desc->release();
        // 白色 = 中性值（visibility/权重语义下 1.0 = 无遮蔽/全通过）
        if (nullTexFallback_) {
            const u32 white = 0xFFFFFFFFu;
            nullTexFallback_->replaceRegion(
                MTL::Region(0, 0, 0, 1, 1, 1), 0, &white, sizeof(white));
        }
    }
    return nullTexFallback_;
}

MTL::Texture* MetalDevice::GetNullDepthFallback() {
    if (!nullDepthFallback_) {
        auto* desc = MTL::TextureDescriptor::alloc()->init();
        desc->setTextureType(MTL::TextureType2D);
        desc->setPixelFormat(MTL::PixelFormatDepth32Float);
        desc->setWidth(1);
        desc->setHeight(1);
        desc->setDepth(1);
        desc->setUsage(MTL::TextureUsageShaderRead);
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
        // iOS（真机 + 模拟器）：Depth 纹理不接受 Shared 存储（MTL 校验断言），
        // Private 纹理又不允许 replaceRegion——1×1 初值（1.0 = 远平面）经
        // Shared 暂存缓冲 + 一次性 blit 上传。macOS 保持 Shared 直写。
        desc->setStorageMode(MTL::StorageModePrivate);
        nullDepthFallback_ = mtlDevice_->newTexture(desc);
        desc->release();
        if (nullDepthFallback_) {
            const float farDepth = 1.0f;
            if (MTL::Buffer* staging =
                    mtlDevice_->newBuffer(sizeof(farDepth), MTL::ResourceStorageModeShared)) {
                std::memcpy(staging->contents(), &farDepth, sizeof(farDepth));
                if (MTL::CommandQueue* q = mtlDevice_->newCommandQueue()) {
                    if (MTL::CommandBuffer* cmd = q->commandBuffer()) {
                        if (MTL::BlitCommandEncoder* blit = cmd->blitCommandEncoder()) {
                            blit->copyFromBuffer(
                                staging, 0, sizeof(farDepth), sizeof(farDepth),
                                MTL::Size(1, 1, 1), nullDepthFallback_, 0, 0,
                                MTL::Origin(0, 0, 0));
                            blit->endEncoding();
                            cmd->commit();
                            cmd->waitUntilCompleted();
                        }
                    }
                    q->release();
                }
                staging->release();
            }
        }
#else
        desc->setStorageMode(MTL::StorageModeShared);
        nullDepthFallback_ = mtlDevice_->newTexture(desc);
        desc->release();
        // 1.0 = 远平面 → 深度比较语义下 "未被遮蔽"
        if (nullDepthFallback_) {
            const float farDepth = 1.0f;
            nullDepthFallback_->replaceRegion(
                MTL::Region(0, 0, 0, 1, 1, 1), 0, &farDepth, sizeof(farDepth));
        }
#endif
    }
    return nullDepthFallback_;
}

MTL::RenderPipelineState* MetalDevice::GetDepthRectClearPipeline() {
    if (depthRectClearPipeline_ || !mtlDevice_) return depthRectClearPipeline_;
    static constexpr const char* kClearDepthMSL =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "vertex float4 clearDepthRectVS(uint vid [[vertex_id]]) {\n"
        "    float2 p = float2((vid << 1) & 2, vid & 2);\n"
        "    return float4(p * 2.0f - 1.0f, 1.0f, 1.0f);\n"
        "}\n";
    NS::Error* err = nullptr;
    auto* src = NS::String::string(kClearDepthMSL, NS::UTF8StringEncoding);
    MTL::Library* lib = mtlDevice_->newLibrary(src, nullptr, &err);
    if (!lib) return nullptr;
    MTL::Function* fn = lib->newFunction(NS::String::string("clearDepthRectVS", NS::UTF8StringEncoding));
    if (fn) {
        auto* psoDesc = MTL::RenderPipelineDescriptor::alloc()->init();
        psoDesc->setVertexFunction(fn);
        psoDesc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        depthRectClearPipeline_ = mtlDevice_->newRenderPipelineState(psoDesc, &err);
        psoDesc->release();
        fn->release();
    }
    lib->release();
    return depthRectClearPipeline_;
}

MTL::DepthStencilState* MetalDevice::GetDepthRectClearDepthState() {
    if (depthRectClearDepthState_ || !mtlDevice_) return depthRectClearDepthState_;
    auto* dsDesc = MTL::DepthStencilDescriptor::alloc()->init();
    dsDesc->setDepthCompareFunction(MTL::CompareFunctionAlways);
    dsDesc->setDepthWriteEnabled(true);
    depthRectClearDepthState_ = mtlDevice_->newDepthStencilState(dsDesc);
    dsDesc->release();
    return depthRectClearDepthState_;
}

MetalCommandBuffer* MetalDevice::GetCommandBuffer(CommandBufferHandle handle) {
    return commandBufferAllocator_.Get(static_cast<u32>(handle));
}

MetalSync* MetalDevice::GetSync(SyncHandle handle) {
    if (handle == handles::INVALID_SYNC) return nullptr;
    return syncAllocator_.Get(static_cast<u32>(handle));
}

MetalQueryPool* MetalDevice::GetQueryPool(QueryPoolHandle handle) {
    return queryPoolAllocator_.Get(static_cast<u32>(handle));
}

MetalShader* MetalDevice::GetShader(ShaderHandle handle) {
    return shaderAllocator_.Get(static_cast<u32>(handle));
}

MetalPipeline* MetalDevice::GetPipeline(PipelineHandle handle) {
    return pipelineAllocator_.Get(static_cast<u32>(handle));
}

MetalSampler* MetalDevice::GetSampler(SamplerHandle handle) {
    return samplerAllocator_.Get(static_cast<u32>(handle));
}

MetalRenderPass* MetalDevice::GetRenderPass(RenderPassHandle handle) {
    if (handle == handles::INVALID_RESOURCE) return nullptr;
    return renderPassAllocator_.Get(handle);
}

void MetalDevice::RegisterPipelineDependency(PipelineHandle pipeline, ShaderHandle shader) {
    if (shader != handles::INVALID_SHADER) {
        std::lock_guard<std::mutex> lock(pipelineDependencyMutex_);
        shaderToPipelines_[shader].push_back(pipeline);
    }
}

void MetalDevice::UnregisterPipelineDependency(PipelineHandle pipeline) {
    std::lock_guard<std::mutex> lock(pipelineDependencyMutex_);
    for (auto& pair : shaderToPipelines_) {
        auto& pipelines = pair.second;
        for (size_t i = 0; i < pipelines.size(); ++i) {
            if (pipelines[i] == pipeline) {
                pipelines.erase_unordered(i);
                break;
            }
        }
    }
}

bool MetalDevice::ReloadShader(ShaderHandle shaderHandle, const void* data, size_t size) {
    MetalShader* shader = GetShader(shaderHandle);
    if (!shader) return false;
    
    // Reload shader module
    if (!shader->Reload(data, size)) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Failed to reload shader: " << shaderHandle << std::endl;
        return false;
    }
    
    // Recreate dependent pipelines
    std::lock_guard<std::mutex> lock(pipelineDependencyMutex_);
    auto it = shaderToPipelines_.find(shaderHandle);
    if (it != shaderToPipelines_.end()) {
        for (PipelineHandle pipelineHandle : it->second) {
            MetalPipeline* pipeline = GetPipeline(pipelineHandle);
            if (pipeline) {
                if (!pipeline->Recreate()) {
                    PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Failed to recreate pipeline: " << pipelineHandle 
                              << " during shader reload." << std::endl;
                } else {
                    PRIMAL_LOG_STREAM(Info, "RHI") << "[MetalDevice] Recreated pipeline: " << pipelineHandle << std::endl;
                }
            }
        }
    }
    
    return true;
}

// === CRTP 实现接口 ===

bool MetalDevice::submitImpl(const QueueSubmitInfo& info) {
    MetalCommandBuffer* cmdBuf = commandBufferAllocator_.Get(static_cast<u32>(info.cmdBuffer));
    if (cmdBuf) {
        if (info.waitSemaphore != handles::INVALID_SYNC) {
            // Default value 1 for binary semaphore simulation if not specified
            cmdBuf->AddWaitSemaphore(info.waitSemaphore, 1);
        }
        if (info.signalSemaphore != handles::INVALID_SYNC) {
            cmdBuf->AddSignalSemaphore(info.signalSemaphore, 1);
        }

        if (info.signalFence != handles::INVALID_SYNC) {
            MetalSync* sync = GetSync(info.signalFence);
            if (sync && sync->GetNativeEvent()) {
                 // VT M0.5 修复:只记录递增目标值并编码 GPU 信号;不再 CPU 端
                 // SetValue 预推进 signaledValue(旧实现使 WaitForSync 立即返回,
                 // 完全不等 GPU — 详见 MetalSync.h 注释)。GPU 执行 encodeSignalEvent
                 // 时 signaledValue 才真实推进。
                 u64 nextVal = sync->AcquireNextSignalValue();
                 // 直接访问 MetalCommandBuffer 的私有成员，因为是 friend
                 if (cmdBuf->mtlCommandBuffer_) {
                     sync->TrackFenceSubmission(cmdBuf->mtlCommandBuffer_);
                     cmdBuf->mtlCommandBuffer_->encodeSignalEvent(sync->GetNativeEvent(), nextVal);
                 }
            }
        }

        // Encode all pending staging blits for this frame BEFORE the user's
        // render/compute passes so subsequent passes see the uploaded data.
        // EncodePendingBlits is a no-op when there are no pending blits.
        if (cmdBuf->mtlCommandBuffer_) {
            stagingAllocator_.EncodePendingBlits(cmdBuf->mtlCommandBuffer_);
        }

        return cmdBuf->Submit();
    }
    return false;
}

SyncHandle MetalDevice::createSyncImpl() {
    u32 id = syncAllocator_.Allocate(mtlDevice_);
    return SyncHandle(id);
}



bool MetalDevice::waitForSyncImpl(SyncHandle handle, u32 timeoutMs) {
    MetalSync* sync = GetSync(handle);
    if (!sync) return false;

    MTL::SharedEvent* event = sync->GetNativeEvent();
    if (!event) return false;

    // VT M0.5:等待 signalFence 提交时记录的目标值(GPU 执行 encodeSignalEvent
    // 才推进 signaledValue)。目标 0 = 从未提交过 signalFence,视为已完成。
    u64 value = sync->GetWaitTarget();
    if (value == 0) return true; // 初始状态，视为已完成
    (void)event;
    return sync->Wait(value, timeoutMs);
}

void MetalDevice::initializeMemoryPool() {
    if (!mtlDevice_) return;

#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE && defined(TARGET_OS_SIMULATOR) && TARGET_OS_SIMULATOR
    // iOS 模拟器：MTLSimDevice 只接受 Private 存储模式的 MTLHeap（Shared
    // Placement 堆触发 newHeapWithDescriptor 断言崩溃），Private 堆又无法
    // 承载 CPU 映射的 Shared 缓冲——池化在模拟器无收益。保持 heap_ 为空，
    // createBufferImpl 走独立分配路径（下方 heap_ 判空回退即为此设计）；
    // 真机与 macOS 不受影响。
    PRIMAL_LOG_STREAM(Info, "RHI")
        << "[MetalDevice] Simulator: skip MTLHeap pool, buffers go standalone" << std::endl;
    return;
#endif

    // 创建 Heap (256MB Shared)
    // 注意：实际应用中应该根据显存大小和需求动态配置
    MTL::HeapDescriptor* heapDesc = MTL::HeapDescriptor::alloc()->init();
    heapDesc->setSize(256 * 1024 * 1024); // 256MB
    heapDesc->setStorageMode(MTL::StorageModeShared);
    heapDesc->setCpuCacheMode(MTL::CPUCacheModeDefaultCache);
    // Use Placement heap — RHIAdaptiveMemoryPool manually manages blocks/offsets.
    // HazardTrackingModeTracked: Metal's default for placement heaps is
    // Untracked, which means buffers allocated from this heap cannot override
    // to Tracked (debug-build assertion, release-build silent fallback to
    // Untracked). MetalBuffer::getResourceOptions forces Tracked on every
    // buffer for cross-cmdbuf safety (SurfaceNets write in cmd buf A,
    // DrawIndirect read in cmd buf B — without tracking, no auto-barrier is
    // inserted between them, causing the "renders correctly for a few frames
    // then corrupts into internal structure flickering" symptom).
    heapDesc->setHazardTrackingMode(MTL::HazardTrackingModeTracked);
    // 使用 Placement 堆，因为 RHIAdaptiveMemoryPool 会手动管理内存块和偏移
    heapDesc->setType(MTL::HeapTypePlacement);

    heap_ = mtlDevice_->newHeap(heapDesc);
    heapDesc->release();
    
    if (heap_) {
        // 创建 RHIAdaptiveMemoryPool
        MemoryPoolDesc poolDesc;
        poolDesc.poolSize = 256 * 1024 * 1024;
        poolDesc.blockSize = 256; // 最小块大小
        poolDesc.name = "MetalSharedPool";
        
        memoryPool_ = new RHIAdaptiveMemoryPool(*this, poolDesc);
        if (memoryPool_->Initialize()) {
            PRIMAL_LOG_STREAM(Info, "RHI") << "[MetalDevice] Memory Pool Initialized (256MB Shared)" << std::endl;
        } else {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Failed to initialize Memory Pool" << std::endl;
        }
    } else {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Failed to create MTLHeap" << std::endl;
    }
}

void MetalDevice::shutdownMemoryPool() {
    if (memoryPool_) {
        memoryPool_->Destroy();
        delete memoryPool_;
        memoryPool_ = nullptr;
    }
    if (heap_) {
        heap_->release();
        heap_ = nullptr;
    }
}

ResourceHandle MetalDevice::createBufferImpl(const BufferDesc& desc) {
    u32 id = bufferAllocator_.Allocate(*this, desc);
    MetalBuffer* buffer = bufferAllocator_.Get(id);
    if (buffer) {
        // 尝试从内存池分配 (仅针对 Shared/Dynamic/Staging 内存)
        // Static 内存通常使用 Private 模式，需要单独的 Heap 或者独立分配
        // TEMP CAL: 池隔离实验——强制全部独立分配，验证 heap 池放置是否
        // 腐蚀 DDGI 数据（PRIMAL_NO_HEAP_POOL=1 启用）。
        if (memoryPool_ && heap_ && !std::getenv("PRIMAL_NO_HEAP_POOL")) {
             // 根据 MetalBuffer::getResourceOptions 的逻辑，Dynamic, Staging, Readback 都是 Shared
             if (desc.memoryUsage == GPUMemoryUsage::Dynamic || 
                 desc.memoryUsage == GPUMemoryUsage::Staging || 
                 desc.memoryUsage == GPUMemoryUsage::Readback) {
                 
                 // 检查大小是否适合池分配 (留一点余量或者限制最大分配)
                 if (desc.size <= memoryPool_->GetDesc().poolSize) {
                     u32 handle = memoryPool_->Allocate(desc.size, 256, desc.memoryUsage);
                     // Allocate returns u32_invalid_id on exhaustion, not 0.
                     // Treating it as a valid handle yields an empty block at
                     // offset 0 and aliases every failed allocation with live
                     // buffers. Leave heap_ unset to use a standalone buffer.
                     if (handle != u32_invalid_id && memoryPool_->IsValidBlock(handle)) {
                         MemoryBlock block = memoryPool_->GetMemoryBlock(handle);
                         buffer->SetHeapAllocation(heap_, block.offset, memoryPool_, handle);
                     }
                 }
             }
        }

        if (buffer->Initialize()) {
            buffer->SetHandle(ResourceHandle(id));
            ResourceManager::Instance().RegisterResource(buffer);
            static bool loggedRM = false;
            if (!loggedRM) {
                PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] RM addr=" << &ResourceManager::Instance()
                          << " registered buffer id=" << id
                          << " handle=" << ResourceHandle(id) << std::endl;
                loggedRM = true;
            }
            return ResourceHandle(id);
        } else {
             PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Buffer Initialize failed for id: " << id << std::endl;
        }
    } else {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Buffer allocation failed" << std::endl;
    }
    bufferAllocator_.Free(id);
    return handles::INVALID_RESOURCE;
}

ResourceHandle MetalDevice::createTextureImpl(const TextureDesc& desc) {
    u32 id = textureAllocator_.Allocate(*this, desc);
    MetalTexture* texture = textureAllocator_.Get(id);
    if (texture) {
        if (texture->Initialize()) {
            texture->SetHandle(ResourceHandle(id));
            return ResourceHandle(id);
        } else {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Texture Initialize failed for id: " << id << std::endl;
        }
    } else {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Texture allocation failed" << std::endl;
    }
    textureAllocator_.Free(id);
    return handles::INVALID_RESOURCE; 
}

ResourceHandle MetalDevice::createTextureViewImpl(const TextureViewDesc& desc) {
    // 1. 获取源纹理
    MetalTexture* sourceTexture = textureAllocator_.Get(u32(desc.texture));
    if (!sourceTexture) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Invalid source texture for view creation" << std::endl;
        return handles::INVALID_RESOURCE;
    }
    
    MTL::Texture* mtlSource = sourceTexture->GetNativeTexture();
    if (!mtlSource) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Source texture has no native object" << std::endl;
        return handles::INVALID_RESOURCE;
    }

    // 2. 构建 TextureDesc
    TextureDesc textureDesc;
    textureDesc.name = "TextureView";
    textureDesc.type = desc.viewType;
    textureDesc.format = desc.format;
    
    // 计算视图的尺寸
    u32 width = std::max(1u, (u32)mtlSource->width() >> desc.mostDetailedMip);
    u32 height = std::max(1u, (u32)mtlSource->height() >> desc.mostDetailedMip);
    u32 depth = std::max(1u, (u32)mtlSource->depth());
    if (sourceTexture->textureDesc_.type == TextureType::Texture3D) {
        depth = std::max(1u, depth >> desc.mostDetailedMip);
    }
    
    textureDesc.size = {width, height, depth};
    textureDesc.mipLevels = desc.mipCount;
    textureDesc.arraySize = desc.arraySize;
    textureDesc.usage = sourceTexture->textureDesc_.usage;
    textureDesc.memoryUsage = sourceTexture->textureDesc_.memoryUsage;
    
    // 3. 分配 MetalTexture 对象
    u32 id = textureAllocator_.Allocate(*this, textureDesc);
    MetalTexture* viewTexture = textureAllocator_.Get(id);
    
    if (viewTexture) {
        // 4. 创建 Metal 视图
        MTL::PixelFormat pixelFormat = ToMTLPixelFormat(desc.format);
        MTL::TextureType textureType = ToMTLTextureType(desc.viewType);
        
        NS::Range levelRange(desc.mostDetailedMip, desc.mipCount);
        NS::Range sliceRange(desc.firstArraySlice, desc.arraySize);
        
        MTL::Texture* mtlView = mtlSource->newTextureView(pixelFormat, textureType, levelRange, sliceRange);
        
        if (mtlView) {
            viewTexture->SetNativeTexture(mtlView);
            viewTexture->SetHandle(ResourceHandle(id));
            viewTexture->SetState(ResourceState::Allocated);
            
            // SetNativeTexture retains, newTextureView creates with +1 retain count
            mtlView->release();
            
            return ResourceHandle(id);
        } else {
             PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Failed to create MTLTexture view" << std::endl;
             textureAllocator_.Free(id);
        }
    } else {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Texture view allocation failed" << std::endl;
    }
    
    return handles::INVALID_RESOURCE;
}

ShaderHandle MetalDevice::createShaderImpl(const void* data, size_t size, ShaderStage stage, const char* entryPoint) {
    u32 id = shaderAllocator_.Allocate(*this, data, size, stage, entryPoint);
    MetalShader* shader = shaderAllocator_.Get(id);
    if (shader && shader->Initialize()) {
        shader->SetHandle(ShaderHandle(id));
        return ShaderHandle(id);
    }
    shaderAllocator_.Free(id);
    return handles::INVALID_SHADER;
}

PipelineHandle MetalDevice::createGraphicsPipelineImpl(const GraphicsPipelineDesc& desc) {
    u32 id = pipelineAllocator_.Allocate(*this);
    MetalPipeline* pipeline = pipelineAllocator_.Get(id);
    if (pipeline && pipeline->Initialize(desc)) {
        pipeline->SetHandle(PipelineHandle(id));
        
        // 注册管线对Shader的依赖，用于热更新
        if (desc.vertexShader != handles::INVALID_SHADER) {
            RegisterPipelineDependency(PipelineHandle(id), desc.vertexShader);
        }
        if (desc.pixelShader != handles::INVALID_SHADER) {
            RegisterPipelineDependency(PipelineHandle(id), desc.pixelShader);
        }
        
        return PipelineHandle(id);
    }
    pipelineAllocator_.Free(id);
    return handles::INVALID_PIPELINE;
}

PipelineHandle MetalDevice::createComputePipelineImpl(const ComputePipelineDesc& desc) {
    u32 id = pipelineAllocator_.Allocate(*this);
    MetalPipeline* pipeline = pipelineAllocator_.Get(id);
    if (pipeline && pipeline->Initialize(desc)) {
        pipeline->SetHandle(PipelineHandle(id));
        
        // 注册管线对Shader的依赖，用于热更新
        if (desc.computeShader != handles::INVALID_SHADER) {
            RegisterPipelineDependency(PipelineHandle(id), desc.computeShader);
        }
        
        return PipelineHandle(id);
    }
    pipelineAllocator_.Free(id);
    return handles::INVALID_PIPELINE;
}

SamplerHandle MetalDevice::createSamplerImpl(const SamplerDesc& desc) {
    u32 id = samplerAllocator_.Allocate(*this);
    MetalSampler* sampler = samplerAllocator_.Get(id);
    if (sampler && sampler->Initialize(desc)) {
        sampler->SetHandle(SamplerHandle(id));
        return SamplerHandle(id);
    }
    samplerAllocator_.Free(id);
    return handles::INVALID_SAMPLER;
}

DescriptorSetLayoutHandle MetalDevice::createDescriptorSetLayoutImpl(const DescriptorSetLayoutDesc& desc) {
    u32 id = descriptorSetLayoutAllocator_.Allocate(*this, desc);
    MetalDescriptorSetLayout* layout = descriptorSetLayoutAllocator_.Get(id);
    if (layout && layout->Initialize()) {
        return DescriptorSetLayoutHandle(id);
    }
    descriptorSetLayoutAllocator_.Free(id);
    return static_cast<DescriptorSetLayoutHandle>(handles::INVALID_RESOURCE);
}

PipelineLayoutHandle MetalDevice::createPipelineLayoutImpl(const PipelineLayoutDesc& desc) {
    u32 id = pipelineLayoutAllocator_.Allocate(*this, desc);
    MetalPipelineLayout* layout = pipelineLayoutAllocator_.Get(id);
    if (layout && layout->Initialize()) {
        return PipelineLayoutHandle(id);
    }
    pipelineLayoutAllocator_.Free(id);
    return static_cast<PipelineLayoutHandle>(handles::INVALID_PIPELINE_LAYOUT);
}

DescriptorSetHandle MetalDevice::createDescriptorSetImpl(const DescriptorSetDesc& desc) {
    u32 id = descriptorSetAllocator_.Allocate(*this, desc);
    MetalDescriptorSet* set = descriptorSetAllocator_.Get(id);
    if (set && set->Initialize()) {
        return DescriptorSetHandle(id);
    }
    descriptorSetAllocator_.Free(id);
    return static_cast<DescriptorSetHandle>(handles::INVALID_RESOURCE);
}

bool MetalDevice::GetTextureSize(ResourceHandle texture, u32& width, u32& height) {
    MetalTexture* tex = GetTexture(texture);
    if (!tex || !tex->GetNativeTexture()) return false;
    width = static_cast<u32>(tex->GetNativeTexture()->width());
    height = static_cast<u32>(tex->GetNativeTexture()->height());
    return true;
}

void MetalDevice::updateDescriptorSetsImpl(u32 writeCount, const WriteDescriptorSet* writes) {
    // Group writes by descriptor set
    // Note: Since WriteDescriptorSet contains the dstSet handle, we can process them one by one
    // or group them. The MetalDescriptorSet::Update takes an array, but it expects them to be for 'this' set?
    // Let's check MetalDescriptorSet::Update signature.
    // void Update(u32 writeCount, const WriteDescriptorSet* writes);
    // It seems it iterates and checks write.dstSet? No, typically Update is called on the set instance
    // and the writes passed to it are for that set. 
    // BUT, the RHI interface is UpdateDescriptorSets(count, writes), where writes can target DIFFERENT sets.
    // So we need to iterate and dispatch.
    
    for (u32 i = 0; i < writeCount; ++i) {
        const WriteDescriptorSet& write = writes[i];
        MetalDescriptorSet* set = GetDescriptorSet(write.dstSet);
        if (set) {
            // We pass a single write to the set
            set->Update(&write, 1);
        }
    }
}

CommandBufferHandle MetalDevice::createCommandBufferImpl(CommandQueueType type) {
    u32 id = commandBufferAllocator_.Allocate(*this, type);
    MetalCommandBuffer* cmdBuf = commandBufferAllocator_.Get(id);
    if (cmdBuf) {
        if (cmdBuf->Initialize()) {
            // Register with global manager
            RegisterCommandBuffer(cmdBuf);
            return CommandBufferHandle(id);
        } else {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] CommandBuffer Initialize failed for id: " << id << std::endl;
        }
    } else {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] CommandBuffer allocation failed" << std::endl;
    }
    commandBufferAllocator_.Free(id);
    return handles::INVALID_COMMAND_BUFFER; 
}

void MetalDevice::destroyBufferImpl(ResourceHandle handle) {
    if (handle == handles::INVALID_RESOURCE) return;
    if (!bufferAllocator_.Get(static_cast<u32>(handle))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Double-free buffer handle=" << (u32)handle << " — skipping" << std::endl;
        return;
    }
    ResourceManager::Instance().UnregisterResource(handle);
    bufferAllocator_.Free(static_cast<u32>(handle));
}

void* MetalDevice::mapBufferImpl(ResourceHandle handle, u64 offset, u64 size) {
    MetalBuffer* buffer = GetBuffer(handle);
    if (!buffer) return nullptr;
    
    // 如果 size 为 0，则映射从 offset 到缓冲区末尾
    if (size == 0) {
        size = buffer->GetDesc().size - offset;
    }
    
    // 获取底层 MTLBuffer
    MTL::Buffer* mtlBuffer = buffer->GetNativeBuffer();
    if (!mtlBuffer) return nullptr;
    
    // 获取缓冲区内容指针并偏移
    u8* ptr = static_cast<u8*>(mtlBuffer->contents());
    if (!ptr) return nullptr;
    
    return ptr + offset;
}

void MetalDevice::unmapBufferImpl(ResourceHandle handle) {
    MetalBuffer* buffer = GetBuffer(handle);
    if (!buffer) return;
    
    MTL::Buffer* mtlBuffer = buffer->GetNativeBuffer();
    if (!mtlBuffer) return;
    
#if defined(PRIMAL_PLATFORM_MACOS)
    // 如果缓冲区是 Managed 模式，需要通知 Metal 修改了范围
    if (mtlBuffer->storageMode() == MTL::StorageModeManaged) {
        mtlBuffer->didModifyRange(NS::Range::Make(0, mtlBuffer->length()));
    }
#endif
}

bool MetalDevice::DestroyTextureAfterCompletion(ResourceHandle handle, u64 lastUseTicket,
                                                u64 completedTicket) {
    if (handle == handles::INVALID_RESOURCE || !lastUseTicket || completedTicket < lastUseTicket ||
        deferred_frame_counter_ || std::getenv("PRIMAL_DEFERRED_FREE")) return false;
    auto* texture = GetTexture(handle);
    if (!texture || !texture->GetTextureDesc().dedicatedAllocation || !texture->GetNativeTexture())
        return false;
    // Drop the owner's reference now. The ordinary destructor will see a null texture.
    texture->SetNativeTexture(nullptr);
    destroyTextureImpl(handle);
    return true;
}

void MetalDevice::destroyTextureImpl(ResourceHandle handle) {
    if (handle == handles::INVALID_RESOURCE) return;
    if (!textureAllocator_.Get(static_cast<u32>(handle))) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[MetalDevice] Double-free texture handle=" << (u32)handle << " — skipping" << std::endl;
        return;
    }
    ResourceManager::Instance().UnregisterResource(handle);
    textureAllocator_.Free(static_cast<u32>(handle));
}
void MetalDevice::destroyShaderImpl(ShaderHandle handle) {
    shaderAllocator_.Free(static_cast<u32>(handle));
}
void MetalDevice::destroyPipelineImpl(PipelineHandle handle) {
    UnregisterPipelineDependency(handle);
    pipelineAllocator_.Free(static_cast<u32>(handle));
}
void MetalDevice::destroySamplerImpl(SamplerHandle handle) {
    samplerAllocator_.Free(static_cast<u32>(handle));
}
void MetalDevice::destroyCommandBufferImpl(CommandBufferHandle handle) {
    if (handle == handles::INVALID_COMMAND_BUFFER) return;
    
    // Unregister from global manager
    UnregisterCommandBuffer(handle);
    
    commandBufferAllocator_.Free(static_cast<u32>(handle));
}

void MetalDevice::destroySyncImpl(SyncHandle handle) {
    MetalSync* sync = syncAllocator_.Get(static_cast<u32>(handle));
    if (sync) {
        MTL::SharedEvent* event = sync->DetachNativeEvent();
        if (event) {
            gc_.DeferredDestroy([event]() {
                event->release();
            });
        }
    }
    syncAllocator_.Free(static_cast<u32>(handle));
}

QueryPoolHandle MetalDevice::createQueryPoolImpl(const QueryPoolDesc& desc) {
    MetalQueryType metalType;
    switch (desc.type) {
        case QueryType::Timestamp:
            metalType = MetalQueryType::Timestamp;
            break;
        case QueryType::Occlusion:
            metalType = MetalQueryType::Occlusion;
            break;
        case QueryType::PipelineStatistics:
            metalType = MetalQueryType::Statistics;
            break;
        default:
            return handles::INVALID_QUERY_POOL;
    }

    u32 id = queryPoolAllocator_.Allocate(mtlDevice_, metalType, desc.queryCount);
    return QueryPoolHandle(id);
}

void MetalDevice::destroyQueryPoolImpl(QueryPoolHandle handle) {
    queryPoolAllocator_.Free(static_cast<u32>(handle));
}

bool MetalDevice::getQueryPoolResultsImpl(QueryPoolHandle handle, u32 firstQuery, u32 queryCount, void* data, size_t stride) {
    MetalQueryPool* pool = GetQueryPool(handle);
    if (!pool) return false;
    return pool->GetResults(firstQuery, queryCount, data, stride);
}

RHISwapChain* MetalDevice::createSwapChainImpl(const SwapChainDesc& desc) {
    MetalSwapChain* swapChain = new MetalSwapChain(*this, desc);
    if (swapChain && swapChain->Initialize()) {
        return swapChain;
    }
    if (swapChain) {
        delete swapChain;
    }
    return nullptr;
}

void MetalDevice::destroySwapChainImpl(RHISwapChain* swapChain) {
    if (swapChain) {
        delete swapChain;
    }
}

MetalDescriptorSet* MetalDevice::GetDescriptorSet(DescriptorSetHandle handle) {
    return descriptorSetAllocator_.Get(static_cast<u32>(handle));
}

MetalDescriptorSetLayout* MetalDevice::GetDescriptorSetLayout(DescriptorSetLayoutHandle handle) {
    return descriptorSetLayoutAllocator_.Get(static_cast<u32>(handle));
}

void MetalDevice::destroyDescriptorSetImpl(DescriptorSetHandle handle) {
    descriptorSetAllocator_.Free(static_cast<u32>(handle));
}

void MetalDevice::destroyDescriptorSetLayoutImpl(DescriptorSetLayoutHandle handle) {
    descriptorSetLayoutAllocator_.Free(static_cast<u32>(handle));
}

void MetalDevice::destroyPipelineLayoutImpl(PipelineLayoutHandle handle) {
    pipelineLayoutAllocator_.Free(static_cast<u32>(handle));
}

RenderPassHandle MetalDevice::createRenderPassImpl(const RenderPassDesc& desc) {
    RenderPassHandle handle = renderPassAllocator_.Allocate(*this, desc);
    if (handle == handles::INVALID_RESOURCE) return handles::INVALID_RESOURCE;

    MetalRenderPass* pass = renderPassAllocator_.Get(handle);
    if (!pass || !pass->Initialize()) {
        renderPassAllocator_.Free(handle);
        return handles::INVALID_RESOURCE;
    }

    return handle;
}

void MetalDevice::destroyRenderPassImpl(RenderPassHandle handle) {
    if (handle == handles::INVALID_RESOURCE) return;

    MetalRenderPass* pass = renderPassAllocator_.Get(handle);
    if (pass) {
        renderPassAllocator_.Free(handle);
    }
}


} // namespace primal::graphics::rhi

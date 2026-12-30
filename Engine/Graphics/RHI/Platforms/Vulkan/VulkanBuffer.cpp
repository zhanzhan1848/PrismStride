/**
 * @file VulkanBuffer.cpp
 * @brief VulkanBuffer 实现
 * @details VMA 集成模式:
 *          - Dynamic/Staging/Readback: VMA_MEMORY_USAGE_AUTO + HOST_VISIBLE,persistent-map
 *          - Static/Immutable:         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE + DEVICE_LOCAL
 *          UpdateData 静态缓冲走 VulkanStagingAllocator 异步 blit 路径。
 * @author GameEngine VulkanCPP Team
 * @date 2026-07-26
 */

#include "VulkanBuffer.h"
#include "VulkanDevice.h"
#include "VulkanHangDiag.h"
#include "VulkanUploadAudit.h"
#include "Graphics/Utilities/CommandGpuTiming.h"
#include "Engine/Common/CoreLogStream.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
// VMA_IMPLEMENTATION 定义在 VulkanDevice.cpp 单 TU 内,这里仅引用声明
#include <vk_mem_alloc.h>
#include "VulkanAllocationTrace.h"
#endif

namespace prism::graphics::rhi {

// 辅助:BufferType → ResourceUsage(Metal 镜像)
static ResourceUsage GetResourceUsageFromBufferType(BufferType type, u32 /*bindFlags*/) {
    switch (type) {
        case BufferType::Vertex:        return ResourceUsage::VertexBuffer;
        case BufferType::Index:         return ResourceUsage::IndexBuffer;
        case BufferType::Constant:      return ResourceUsage::ConstantBuffer;
        case BufferType::Structured:    return ResourceUsage::ShaderResource | ResourceUsage::UnorderedAccess;
        case BufferType::Indirect:      return ResourceUsage::IndirectArg;
        case BufferType::Raw:           return ResourceUsage::ShaderResource | ResourceUsage::UnorderedAccess
                                                       | ResourceUsage::CopySource | ResourceUsage::CopyDest;
        default:                        return ResourceUsage::None;
    }
}

namespace {

// BufferType + bindFlags → VkBufferUsageFlags 转换(独立函数,供构造和 Initialize 复用)
//
// 引擎很多 caller 设置 desc.bindFlags 包含 ResourceUsage bits(IndirectArg/
// ConstantBuffer/UnorderedAccess/...)和 BufferUsageFlags bits(Indirect/Uniform/
// Storage/Vertex/Index/TransferSrc|Dst),但只有 desc.type 进入 BufferTypeToVkUsage
// 时被翻译。结果:
//   - GPUCullingPipeline indirect_args_buffer (bindFlags=IndirectArg|TransferDst,
//     type=Structured):缺 INDIRECT_BUFFER_BIT
//   - GPUDrivenDrawPipeline indirect_draw_buffer (bindFlags=Indirect|Storage,
//     type=Unknown):只剩 TRANSFER_SRC|DST,验证错误 "descriptorType STORAGE_BUFFER
//     but only TRANSFER flags"
//
// 这里把 desc.bindFlags 的两套位都翻译到 Vulkan 等价 bit。
VkBufferUsageFlags BufferDescToVkUsage(BufferType type, u32 bindFlags) {
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT
                             | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    switch (type) {
        case BufferType::Vertex:    usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT; break;
        case BufferType::Index:     usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT; break;
        case BufferType::Constant:  usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT; break;
        case BufferType::Structured:
        case BufferType::Raw:       usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; break;
        case BufferType::Indirect:  usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT; break;
        default: break;
    }

    // ResourceUsage bits (engine-wide convention; matches RHIResource.h enum)
    if (bindFlags & static_cast<u32>(ResourceUsage::ShaderResource))  usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (bindFlags & static_cast<u32>(ResourceUsage::UnorderedAccess)) usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (bindFlags & static_cast<u32>(ResourceUsage::CopySource))      usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (bindFlags & static_cast<u32>(ResourceUsage::CopyDest))        usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (bindFlags & static_cast<u32>(ResourceUsage::IndexBuffer))     usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (bindFlags & static_cast<u32>(ResourceUsage::VertexBuffer))    usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (bindFlags & static_cast<u32>(ResourceUsage::ConstantBuffer))  usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (bindFlags & static_cast<u32>(ResourceUsage::IndirectArg))     usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

    // BufferUsageFlags bits (RHI-side fine-grained flags; mirrors VkBufferUsageFlagBits)
    if (bindFlags & static_cast<u32>(BufferUsageFlags::TransferSrc)) usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (bindFlags & static_cast<u32>(BufferUsageFlags::TransferDst)) usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (bindFlags & static_cast<u32>(BufferUsageFlags::Uniform))     usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (bindFlags & static_cast<u32>(BufferUsageFlags::Storage))     usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (bindFlags & static_cast<u32>(BufferUsageFlags::Index))       usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (bindFlags & static_cast<u32>(BufferUsageFlags::Vertex))      usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (bindFlags & static_cast<u32>(BufferUsageFlags::Indirect))    usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

    return usage;
}

} // anonymous namespace

VulkanBuffer::VulkanBuffer(VulkanDevice& device, const BufferDesc& desc)
    : RHIResource(device, ResourceDesc(
          ResourceType::Buffer,
          GetResourceUsageFromBufferType(desc.type, desc.bindFlags),
          // Engine callers split between `desc.usage` (legacy/primary) and
          // `desc.memoryUsage` (compat field). Pick whichever is set so
          // neither convention silently falls through to GPU-only allocation.
          (desc.memoryUsage != GPUMemoryUsage::Unknown) ? desc.memoryUsage : desc.usage,
          desc.size,
          desc.name.c_str())),
      vkUsageFlags_(BufferDescToVkUsage(desc.type, desc.bindFlags))
{
}

VulkanBuffer::VulkanBuffer(VulkanBuffer&& other) noexcept
    : RHIResource(std::move(other)),
      vkBuffer_(other.vkBuffer_),
      allocation_(other.allocation_),
      persistentMappedPtr_(other.persistentMappedPtr_),
      vkUsageFlags_(other.vkUsageFlags_) {
    other.vkBuffer_ = VK_NULL_HANDLE;
    other.allocation_ = nullptr;
    other.persistentMappedPtr_ = nullptr;
    other.vkUsageFlags_ = 0;
}

VulkanBuffer& VulkanBuffer::operator=(VulkanBuffer&& other) noexcept {
    if (this != &other) {
        destroyImpl();
        RHIResource::operator=(std::move(other));
        vkBuffer_ = other.vkBuffer_;
        allocation_ = other.allocation_;
        persistentMappedPtr_ = other.persistentMappedPtr_;
        vkUsageFlags_ = other.vkUsageFlags_;
        other.vkBuffer_ = VK_NULL_HANDLE;
        other.allocation_ = nullptr;
        other.persistentMappedPtr_ = nullptr;
        other.vkUsageFlags_ = 0;
    }
    return *this;
}

VulkanBuffer::~VulkanBuffer() {
    destroyImpl();
}

static upload_audit::Group* UploadGroup(ResourceUsage usage) {
    auto* s = upload_audit::active;
    if (!s) return nullptr;
    if (s->textureStaging) return &s->texture;
    if (!s->geometry) return nullptr;
    if (usage == ResourceUsage::VertexBuffer) return &s->vertex;
    if (usage == ResourceUsage::IndexBuffer) return &s->index;
    return nullptr;
}

bool VulkanBuffer::Initialize() {
    if (desc_.size == 0) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[VulkanBuffer] Initialize failed: size is 0" << std::endl;
        return false;
    }

    VulkanDevice& vkDevice = static_cast<VulkanDevice&>(device_);
    VmaAllocator allocator = vkDevice.GetVmaAllocator();
    if (!allocator) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[VulkanBuffer] VMA allocator not initialized" << std::endl;
        return false;
    }

    // === Buffer usage flags(已在构造时缓存)===
    VkBufferUsageFlags usage = vkUsageFlags_;

    // === VMA allocation create flags ===
    VmaAllocationCreateFlags allocFlags = 0;
    VmaMemoryUsage vmaUsage = VMA_MEMORY_USAGE_AUTO;

    switch (desc_.memoryUsage) {
        case GPUMemoryUsage::Dynamic:
        case GPUMemoryUsage::Staging:
            // CPU 写 → GPU 读:host-visible + persistent-map(避免反复 Map/Unmap)
            allocFlags |= VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                        | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            vmaUsage = VMA_MEMORY_USAGE_AUTO;
            break;
        case GPUMemoryUsage::Readback:
            // GPU 写 → CPU 读:host-visible + random access(因为 CPU 读取模式不可预测)
            allocFlags |= VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                        | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            vmaUsage = VMA_MEMORY_USAGE_AUTO;
            break;
        case GPUMemoryUsage::Static:
        case GPUMemoryUsage::Immutable:
        default:
            // GPU-only:device-local,CPU 不可见,UpdateData 走 staging blit
            vmaUsage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            break;
    }

    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = desc_.size;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.flags = 0;

    VmaAllocationCreateInfo allocCI{};
    allocCI.flags = allocFlags;
    allocCI.usage = vmaUsage;
    allocCI.memoryTypeBits = 0;
    allocCI.pool = nullptr;
    allocCI.pUserData = nullptr;
    allocCI.priority = 0.5f;

    VmaAllocationInfo allocInfo{};
    auto* audit = UploadGroup(desc_.usage);
    const auto createStart = upload_audit::Start(audit);
    VkResult res = vmaCreateBuffer(allocator, &ci, &allocCI, &vkBuffer_, &allocation_, &allocInfo);
    if (audit) upload_audit::Record(audit->create, createStart, res);
    if (res != VK_SUCCESS) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[VulkanBuffer] vmaCreateBuffer failed: " << res
                  << " size=" << desc_.size << " name='" << (desc_.name ? desc_.name : "") << "'" << std::endl;
        return false;
    }

    TraceAllocation(allocator, allocation_, desc_.name, true);
    // Persistent-mapped buffers:VMA 已经映射好了,缓存指针
    if (allocFlags & VMA_ALLOCATION_CREATE_MAPPED_BIT) {
        persistentMappedPtr_ = allocInfo.pMappedData;
        // 显式清零(避免 GPU 在 producer 写之前读到脏数据,与 MetalBuffer 行为一致)
        if (persistentMappedPtr_) {
            const auto zeroStart = upload_audit::Start(audit);
            std::memset(persistentMappedPtr_, 0, desc_.size);
            if (audit) upload_audit::Record(audit->zero, zeroStart);
        }
    }

    if (audit) {
        // The host's TexStaging buffer feeds an image. Only the vertex and index
        // buffers in this window are themselves the final geometry destinations.
        auto& roles = upload_audit::active->textureStaging ? audit->staging : audit->destination;
        roles[allocInfo.memoryType].Add(allocInfo.size, persistentMappedPtr_);
    }

    // Debug label
    if (desc_.name && vkDevice.GetNativeDevice()) {
        VkDebugUtilsObjectNameInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
        info.objectType = VK_OBJECT_TYPE_BUFFER;
        info.objectHandle = reinterpret_cast<u64>(vkBuffer_);
        info.pObjectName = desc_.name;
        // Best-effort:函数指针可能未加载,失败不影响功能
        if (auto* setName = vkDevice.GetDebugUtilsSetObjectName()) {
            setName(vkDevice.GetNativeDevice(), &info);
        }
    }

    state_ = ResourceState::Ready;
    return true;
}

void VulkanBuffer::destroyImpl() {
    if (vkBuffer_ != VK_NULL_HANDLE || allocation_ != nullptr) {
        VkBuffer buffer = vkBuffer_;
        VmaAllocation alloc = allocation_;
        VmaAllocator allocator = static_cast<VulkanDevice&>(device_).GetVmaAllocator();

        device_.GetGarbageCollector().DeferredDestroy([allocator, buffer, alloc]() {
            if (allocator && buffer != VK_NULL_HANDLE && alloc) {
                TraceAllocation(allocator, alloc, nullptr, false);
                vmaDestroyBuffer(allocator, buffer, alloc);
            }
        });
    }

    vkBuffer_ = VK_NULL_HANDLE;
    allocation_ = nullptr;
    persistentMappedPtr_ = nullptr;
}

void VulkanBuffer::DestroyAfterCompletion() {
    if (vkBuffer_ != VK_NULL_HANDLE || allocation_ != nullptr) {
        VkBuffer buffer = vkBuffer_;
        VmaAllocation alloc = allocation_;
        VmaAllocator allocator = static_cast<VulkanDevice&>(device_).GetVmaAllocator();
        if (allocator && buffer != VK_NULL_HANDLE && alloc) {
            TraceAllocation(allocator, alloc, nullptr, false);
            vmaDestroyBuffer(allocator, buffer, alloc);
        }
    }
    vkBuffer_ = VK_NULL_HANDLE;
    allocation_ = nullptr;
    persistentMappedPtr_ = nullptr;
}

void* VulkanBuffer::mapImpl(u64 offset, u64 /*size*/) {
    // Persistent-mapped 路径(零成本):Dynamic/Staging/Readback 走这里
    if (persistentMappedPtr_) {
        // 2026-09-22 修复：非 coherent 的 HOST_VISIBLE(如 MoltenVK Managed)
        // 必须 invalidate 后 CPU 才能看到 GPU 写入——否则读到 stale 视图。
        // 神经采集 take 的平面在 25% 处被截断即此根因；对 coherent 内存
        // 本调用是无害 no-op。
        VulkanDevice& vkDev = static_cast<VulkanDevice&>(device_);
        vmaInvalidateAllocation(vkDev.GetVmaAllocator(), allocation_, 0, VK_WHOLE_SIZE);
        return static_cast<u8*>(persistentMappedPtr_) + offset;
    }

    // 非 persistent 路径(理论上只在静态缓冲区显式 map 时出现 — 通常被 CanMap() 拒绝)
    if (vkBuffer_ == VK_NULL_HANDLE || !allocation_) return nullptr;

    VulkanDevice& vkDevice = static_cast<VulkanDevice&>(device_);
    VmaAllocator allocator = vkDevice.GetVmaAllocator();
    void* ptr = nullptr;
    VkResult res = vmaMapMemory(allocator, allocation_, &ptr);
    if (res != VK_SUCCESS) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[VulkanBuffer] vmaMapMemory failed: " << res << std::endl;
        return nullptr;
    }
    return static_cast<u8*>(ptr) + offset;
}

void VulkanBuffer::unmapImpl() {
    // Persistent-mapped 缓冲区永远不应该 unmap(VMA 拥有映射),但在非 coherent 堆上
    // CPU 写入后必须 flush(coherent 堆上 VMA 内部为 no-op)。
    if (persistentMappedPtr_) {
        if (allocation_ && desc_.memoryUsage != GPUMemoryUsage::Readback) {
            VulkanDevice& vkDev = static_cast<VulkanDevice&>(device_);
            vmaFlushAllocation(vkDev.GetVmaAllocator(), allocation_, 0, VK_WHOLE_SIZE);
        }
        return;
    }
    if (!allocation_) return;

    VulkanDevice& vkDevice = static_cast<VulkanDevice&>(device_);
    VmaAllocator allocator = vkDevice.GetVmaAllocator();
    vmaUnmapMemory(allocator, allocation_);
}

bool VulkanBuffer::updateDataImpl(const void* data, u64 size, u64 offset) {
    if (!data || size == 0) return false;
    if (offset > desc_.size || size > desc_.size-offset) return false;

    auto* audit = UploadGroup(desc_.usage);
    if (audit) {
        audit->Request(size);
        if (persistentMappedPtr_) ++audit->mappedWrites;
        else ++audit->staged;
    }

    // Fast path:persistent-mapped(Dynamic/Staging/Readback)
    if (persistentMappedPtr_) {
        const auto copyStart = upload_audit::Start(audit);
        std::memcpy(static_cast<u8*>(persistentMappedPtr_) + offset, data, size);
        if (audit) upload_audit::Record(audit->copy, copyStart);
        // VMA rounds to the non-coherent atom size and skips coherent heaps.
        const auto& vk = static_cast<VulkanDevice&>(device_);
        const auto flushStart = upload_audit::Start(audit);
        const auto result = vmaFlushAllocation(vk.GetVmaAllocator(), allocation_, offset, size);
        if (audit) upload_audit::Record(audit->flush, flushStart, result);
        return result == VK_SUCCESS;
    }

    // T4.6.5 part 30.11 (Bug H): slow path — Static/Immutable buffers are
    // DEVICE_LOCAL (no CPU mapping). Stage through a transient HOST_VISIBLE
    // buffer + vkCmdCopyBuffer on the graphics queue. This is called once per
    // Sponza mesh at init (~400 calls) and silently failing here was the root
    // cause of pure-black output: mesh vertex/index buffers stayed zeroed,
    // Stage2/Stage3 rasterized degenerate triangles, GBuffer stayed at clear.
    VulkanDevice& vkDev = static_cast<VulkanDevice&>(device_);
    VmaAllocator allocator = vkDev.GetVmaAllocator();
    if (allocator == VK_NULL_HANDLE || vkBuffer_ == VK_NULL_HANDLE) return false;

    // 1. Create + fill staging buffer (HOST_VISIBLE, persistent-mapped).
    VkBufferCreateInfo stagingCI{};
    stagingCI.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    stagingCI.size = size;
    stagingCI.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    stagingCI.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo stagingACI{};
    stagingACI.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                     | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    stagingACI.usage = VMA_MEMORY_USAGE_AUTO;

    VkBuffer stagingBuf = VK_NULL_HANDLE;
    VmaAllocation stagingAlloc = nullptr;
    VmaAllocationInfo stagingInfo{};
    const auto stagingStart = upload_audit::Start(audit);
    const auto stagingResult = vmaCreateBuffer(allocator, &stagingCI, &stagingACI,
                                                &stagingBuf, &stagingAlloc, &stagingInfo);
    if (audit) upload_audit::Record(audit->stagingCreate, stagingStart, stagingResult);
    if (stagingResult != VK_SUCCESS) {
        PRIMAL_LOG_STREAM(Error, "RHI") << "[VulkanBuffer] updateDataImpl: staging vmaCreateBuffer failed"
                  << " size=" << size << std::endl;
        return false;
    }
    if (audit) {
        if (!stagingInfo.pMappedData) upload_audit::StopProbe("missing mapped staging", VK_ERROR_MEMORY_MAP_FAILED);
        audit->staging[stagingInfo.memoryType].Add(stagingInfo.size, stagingInfo.pMappedData);
    }
    const auto copyStart = upload_audit::Start(audit);
    std::memcpy(stagingInfo.pMappedData, data, size);
    if (audit) upload_audit::Record(audit->copy, copyStart);
    const auto flushStart = upload_audit::Start(audit);
    const auto flushResult = vmaFlushAllocation(allocator, stagingAlloc, 0, size);
    if (audit) upload_audit::Record(audit->flush, flushStart, flushResult);

    // 2. One-time-use command buffer on the graphics queue.
    // T4.6.5 part 30.11: each VulkanCommandBuffer owns its own VkCommandPool;
    // there is no device-wide accessor. Create a transient pool here, use
    // once, and tear down. Transient pool flag lets the driver recycle.
    VkDevice vkDevice = vkDev.GetNativeDevice();
    u32 queueFamily = vkDev.GetGraphicsQueueFamily();
    if (queueFamily == UINT32_MAX) {
        vmaDestroyBuffer(allocator, stagingBuf, stagingAlloc);
        return false;
    }
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pci.queueFamilyIndex = queueFamily;
    VkCommandPool pool = VK_NULL_HANDLE;
    if (vkCreateCommandPool(vkDevice, &pci, nullptr, &pool) != VK_SUCCESS) {
        vmaDestroyBuffer(allocator, stagingBuf, stagingAlloc);
        return false;
    }
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    allocInfo.commandPool = pool;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(vkDevice, &allocInfo, &cmd) != VK_SUCCESS) {
        vkDestroyCommandPool(vkDevice, pool, nullptr);
        vmaDestroyBuffer(allocator, stagingBuf, stagingAlloc);
        return false;
    }
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const auto beginResult = vkBeginCommandBuffer(cmd, &beginInfo);
    if (audit && beginResult != VK_SUCCESS) upload_audit::StopProbe("begin upload", beginResult);

    auto cleanup = [&](QueryPoolHandle release) {
        vkFreeCommandBuffers(vkDevice, pool, 1, &cmd);
        vkDestroyCommandPool(vkDevice, pool, nullptr);
        vmaDestroyBuffer(allocator, stagingBuf, stagingAlloc);
        if (release != handles::INVALID_QUERY_POOL) vkDev.ReturnUploadQueries(release);
    };
    if (beginResult != VK_SUCCESS) {
        cleanup(handles::INVALID_QUERY_POOL);
        return false;
    }
    const auto timestamps = CommandGpuTiming::AcquireUploadPool(vkDev);
    auto* queries = timestamps != handles::INVALID_QUERY_POOL ? vkDev.GetQueryPool(timestamps) : nullptr;
    const VkQueryPool native = queries ? queries->GetNativePool() : VK_NULL_HANDLE;
    if (native) {
        vkCmdResetQueryPool(cmd, native, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, native, 0);
    }
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = offset;
    region.size = size;
    vkCmdCopyBuffer(cmd, stagingBuf, vkBuffer_, 1, &region);

    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT
                          | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = vkBuffer_;
    barrier.offset = offset;
    barrier.size = size;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
            | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 1, &barrier, 0, nullptr);

    if (native) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, native, 1);
    const auto endResult = vkEndCommandBuffer(cmd);
    if (audit && endResult != VK_SUCCESS) upload_audit::StopProbe("end upload", endResult);

    if (endResult != VK_SUCCESS) {
        cleanup(timestamps);
        return false;
    }

    // 3. Submit + wait (synchronous — caller expects data ready on return).
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    u64 submitTicket = 0;
    const auto submitStart = upload_audit::Start(audit);
    const bool submitted = vkDev.SubmitOnGraphicsQueue(si, VK_NULL_HANDLE, &submitTicket);
    if (audit) upload_audit::Record(audit->submit, submitStart, submitted ? VK_SUCCESS : VK_ERROR_UNKNOWN);
    if (!submitted) {
        cleanup(timestamps);
        return false;
    }
    VkResult waitResult = VK_SUCCESS;
    {
        // R10 taskC：queueWaitIdle 在队列楔死时无限阻塞；门控看门狗。
        hangdiag::ScopedHangWatch wait("queueWaitIdle", "VulkanBuffer.syncUpload");
        const auto waitStart = upload_audit::Start(audit);
        waitResult = vkQueueWaitIdle(vkDev.GetGraphicsQueue());
        if (audit) upload_audit::Record(audit->idle, waitStart, waitResult);
    }
    if (submitTicket) {
        vkDev.GraphicsTimeline().CompleteLatest(submitTicket, waitResult == VK_SUCCESS);
    }

    // Without completion, leave the query in the device allocator until teardown.
    if (waitResult == VK_SUCCESS)
        CommandGpuTiming::UploadAfterWait(vkDev, timestamps, submitTicket, "buffer");
    cleanup(waitResult == VK_SUCCESS ? timestamps : handles::INVALID_QUERY_POOL);
    return waitResult == VK_SUCCESS;
}

} // namespace prism::graphics::rhi

#include "VulkanUploadAudit.h"
#include "VulkanDevice.h"
#include "VulkanHangDiag.h"
#include "Engine/Common/CoreLogStream.h"
#include <vk_mem_alloc.h>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <new>

namespace prism::graphics::rhi::upload_audit {

thread_local constinit Session* active{};
// If a host exits early, release its diagnostic storage without fabricating a terminal record.
static thread_local std::unique_ptr<Session> owner;

Count Now() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] void StopProbe(const char* reason, int result) {
    PRIMAL_LOG_STREAM(Error, "RHI") << "[P0Upload] " << (active ? active->label : "inactive")
        << " aborted: " << reason << " result=" << result << std::endl;
    std::_Exit(7); // Only test hosts open a Session. No destructor-based GPU cleanup.
}

void RequireCoherentStaging(VmaAllocator allocator, VmaAllocation allocation) {
    VkMemoryPropertyFlags flags{};
    vmaGetAllocationMemoryProperties(allocator, allocation, &flags);
    if (!(flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        PRIMAL_LOG_STREAM(Warn, "RHI")
            << "[P0Upload] staging is not host coherent; vmaFlushAllocation will be used on encode"
            << std::endl;
    }
}

void Record(Metric& metric, Count start, int result) {
    const Count elapsed = Now() - start;
    ++metric.calls;
    metric.ns += elapsed;
    if (elapsed > metric.maxNs) metric.maxNs = elapsed;
    if (result != VK_SUCCESS) {
        if (!metric.errors) metric.firstError = result;
        ++metric.errors;
        if (active) StopProbe("audited Vulkan operation", result);
    }
}

bool Requested() {
    const char* path = std::getenv("PRIMAL_VK_UPLOAD_AUDIT");
    return path && *path;
}

void Begin(const char* label) {
    if (!Requested() || active) return;
    owner.reset(new (std::nothrow) Session{});
    active = owner.get();
    if (!active) return;
    active->path = std::getenv("PRIMAL_VK_UPLOAD_AUDIT");
    active->label = label;
    if (hangdiag::Enabled()) StopProbe("incompatible fence diagnostic", VK_ERROR_FEATURE_NOT_PRESENT);
    active->begin = Now();
}

static void MetricJson(std::ostream& out, const char* key, const Metric& m) {
    out << ",\"" << key << "\":{\"calls\":" << m.calls << ",\"ns\":" << m.ns
        << ",\"max_ns\":" << m.maxNs << ",\"errors\":" << m.errors
        << ",\"first_error\":" << m.firstError << "}";
}

static void PlacementsJson(std::ostream& out, const char* key, const Placement* roles,
                           const VkPhysicalDeviceMemoryProperties& memory) {
    out << ",\"" << key << "\":[";
    bool first = true;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        const auto& p = roles[i];
        if (!p.allocations) continue;
        out << (first ? "{" : ",{") << "\"memory_type\":" << i << ",\"allocations\":" << p.allocations
            << ",\"mapped\":" << p.mapped << ",\"vma_bytes\":" << p.vmaBytes << "}";
        first = false;
    }
    out << "]";
}

static void GroupJson(std::ostream& out, const char* key, const Group& g,
                      const VkPhysicalDeviceMemoryProperties& memory) {
    Count mapped{}, coherent{};
    for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        const auto n = g.destination[i].mapped + g.staging[i].mapped;
        mapped += n;
        if (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) coherent += n;
    }
    out << ",\"" << key << "\":{\"requests\":" << g.requests << ",\"bytes\":" << g.bytes
        << ",\"largest_bytes\":" << g.largest << ",\"mapped_allocations\":" << mapped
        << ",\"coherent_mappings\":" << coherent << ",\"staged_writes\":" << g.staged
        << ",\"mapped_writes\":" << g.mappedWrites;
    out << ",\"request_sizes\":[";
    bool first = true;
    unsigned power = 0;
    for (const auto& bucket : g.sizes) {
        if (bucket.requests) {
            out << (first ? "{" : ",{") << "\"upper_log2_bytes\":" << power
                << ",\"requests\":" << bucket.requests << ",\"bytes\":" << bucket.bytes << "}";
            first = false;
        }
        ++power;
    }
    out << "]";
    PlacementsJson(out, "destination", g.destination, memory);
    PlacementsJson(out, "staging", g.staging, memory);
    MetricJson(out, "vma_create", g.create);
    MetricJson(out, "vma_staging_create", g.stagingCreate);
    MetricJson(out, "zero", g.zero);
    MetricJson(out, "copy", g.copy);
    MetricJson(out, "flush", g.flush);
    MetricJson(out, "queue_submit", g.submit);
    MetricJson(out, "queue_wait_idle", g.idle);
    MetricJson(out, "wait_for_fences", g.fence);
    out << "}";
}

// Snapshot outside timed windows. VMA blocks include retained space and may
// span several heaps. Never expose VMA's estimated budget as a driver reading.
static void DeviceJson(std::ostream& out, VulkanDevice& device, const VkPhysicalDeviceMemoryProperties& layout) {
    // The allocation type and physical heap layout remain available without VK_EXT_memory_budget.
    out << ",\"memory_types\":[";
    for (std::uint32_t i = 0; i < layout.memoryTypeCount; ++i)
        out << (i ? ",{" : "{") << "\"heap\":" << layout.memoryTypes[i].heapIndex
            << ",\"flags\":" << layout.memoryTypes[i].propertyFlags << "}";
    out << "],\"memory_heaps\":[";
    for (std::uint32_t i = 0; i < layout.memoryHeapCount; ++i)
        out << (i ? ",{" : "{") << "\"size_bytes\":" << layout.memoryHeaps[i].size
            << ",\"flags\":" << layout.memoryHeaps[i].flags << "}";
    out << "]";
    const auto phys = device.GetNativePhysicalDevice();
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(phys, &properties);
    out << ",\"vendor_id\":" << properties.vendorID << ",\"device_id\":" << properties.deviceID
        << ",\"driver_version\":" << properties.driverVersion << ",\"device_type\":" << properties.deviceType;
    VmaBudget heaps[VK_MAX_MEMORY_HEAPS]{};
    vmaGetHeapBudgets(device.GetVmaAllocator(), heaps);
    Count blocks{}, allocations{};
    for (const auto& heap : heaps) {
        blocks += heap.statistics.blockBytes;
        allocations += heap.statistics.allocationBytes;
    }
    out << ",\"vma_block_bytes\":" << blocks << ",\"vma_allocation_bytes\":" << allocations;
    // VulkanDevice opts into VK_EXT_memory_budget only with this flag. A
    // physical device advertising the extension does not imply that we enabled it.
    if (!hangdiag::BudgetDiagEnabled()) {
        out << ",\"driver_heaps\":null,\"budget_reason\":\"PRIMAL_VK_MEM_BUDGET_DIAG disabled\"";
        return;
    }
    if (!hangdiag::MemoryBudgetSupported(phys)) {
        out << ",\"driver_heaps\":null,\"budget_reason\":\"VK_EXT_memory_budget unavailable\"";
        return;
    }
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 memory{};
    memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    memory.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(phys, &memory);
    out << ",\"driver_heaps\":[";
    for (uint32_t i = 0; i < memory.memoryProperties.memoryHeapCount; ++i)
        out << (i ? ",{" : "{") << "\"index\":" << i << ",\"budget_bytes\":" << budget.heapBudget[i]
            << ",\"usage_bytes\":" << budget.heapUsage[i] << "}";
    out << "]";
}

void End(VulkanDevice& device) {
    if (!active) return;
    const Count elapsed = Now() - active->begin;
    if (active->ringAllocation) {
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(device.GetVmaAllocator(), active->ringAllocation, &info);
        active->ring.staging[info.memoryType].Add(info.size, info.pMappedData);
    }
    const Session& s = *active;
    active = nullptr;
    const VkPhysicalDeviceMemoryProperties* memory{};
    vmaGetMemoryProperties(device.GetVmaAllocator(), &memory);
    std::ofstream out(s.path, std::ios::app);
    out << "{\"schema\":3,\"backend\":\"vulkan\",\"window\":\"" << s.label
        << "\",\"wall_ns\":" << elapsed << ",\"hang_diag\":" << int(hangdiag::Enabled())
        << ",\"scene_ns\":" << s.loadNs << ",\"geometry_ns\":" << s.geometryNs
        << ",\"decode_ns\":" << s.decodeNs << ",\"materials_ns\":" << s.materialsNs
        << ",\"sdf_ns\":" << s.sdfNs << ",\"sdf\":\"" << s.sdf << "\",\"init_ns\":" << s.initNs
        << ",\"shared_linear\":" << int(s.sharedLinear) << ",\"texture_calls\":" << s.textureCalls
        << ",\"diffuse_sources\":" << s.diffuseSources
        << ",\"fixture_upload_ns\":" << s.uploadNs
        << ",\"capacity_bytes\":" << s.capacity << ",\"reserved_bytes\":" << s.reserve
        << ",\"high_water_bytes\":" << s.highWater << ",\"overflows\":" << s.overflows
        << ",\"pending_before_flush\":" << s.pending << ",\"readback_bytes\":" << s.readbackBytes
        << ",\"readback_fnv1a64\":" << s.fingerprint << ",\"errors\":" << s.errors;
    GroupJson(out, "vertex", s.vertex, *memory);
    GroupJson(out, "index", s.index, *memory);
    GroupJson(out, "texture", s.texture, *memory);
    GroupJson(out, "ring", s.ring, *memory);
    GroupJson(out, "fallback", s.fallback, *memory);
    DeviceJson(out, device, *memory);
    out << "}\n";
    out.close();
    if (!out) PRIMAL_LOG_STREAM(Error, "RHI") << "[UploadAudit] write failed";
    owner.reset();
}

} // namespace prism::graphics::rhi::upload_audit

// P0 only. Use the production SVT worker, uploader, feedback and page-table CS.
// No prefetch after the pinned root. Each UV view is sampled for twelve turns.
#include "Engine/Common/CoreLogStream.h"
#include "Graphics/RHI/Core/CardSurfaceIdentity.h"
#include "third_party/VulkanMemoryAllocator/include/vk_mem_alloc.h"
#include <chrono>
#include <cstdlib>
#include <sstream>

namespace vt_replay {
using Clock = std::chrono::steady_clock;
using primal::graphics::rhi::card_surface_identity::Hash;
constexpr u32 Dwell = 12;
constexpr u32 W = sample_pass::kOutW;
constexpr u64 FeedbackBytes = u64(W) * W * sizeof(u32);
constexpr u64 ReadbackBytes = FeedbackBytes + 16 * 4 * sizeof(u32); // 4x4 RGBA32_UINT
struct View { u32 x, y, pages; };
// The top-left quadrant contains the fallback addresses. Keep it out of the
// 12-page pressure route and exercise its root collision in a fresh system.
constexpr View Route[] = {{2,0,1}, {2,0,2}, {2,2,2}, {0,2,2}, {2,2,2},
                          {2,0,2}, {0,2,2}, {2,2,2}, {2,0,1}};
constexpr View Alias[] = {{0,0,1}, {3,3,1}};

static u32 Color(u32 page) {
    // Each solid 4x4 block lies on the RGB565 endpoint lattice. Blue stays
    // at 255 to avoid the baker's low-bit perturbation of equal endpoints.
    constexpr u32 red[] = {0, 66, 189, 255};
    return red[page % 4] | ((page / 4) * 85 << 8) | 0xffff0000u;
}

static bool Matches(u32 rgb, u32 page) {
    const u32 ref = Color(page);
    // BC1 endpoint expansion can round by one UNorm8 code.
    return (rgb >> 16) == (ref >> 16) &&
           std::abs(int(rgb & 255) - int(ref & 255)) <= 1 &&
           std::abs(int((rgb >> 8) & 255) - int((ref >> 8) & 255)) <= 1;
}

static bool Allocation(VulkanDevice& vk, virtual_texture_system& sys, const char* route, const char* point) {
    auto* atlas = vk.GetTexture(sys.atlas_texture(0));
    if (!atlas || !atlas->GetNativeImage() || !atlas->GetAllocation()) return false;
    VmaAllocationInfo2 a{};
    vmaGetAllocationInfo2(vk.GetVmaAllocator(), atlas->GetAllocation(), &a);
    const auto& info = a.allocationInfo;
    const auto& d = atlas->GetTextureDesc();
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(vk.GetNativeDevice(), atlas->GetNativeImage(), &req);
    if (d.size.x != 512 || d.size.y != 512 || !info.deviceMemory || !req.size || info.size < req.size ||
        !req.alignment || info.offset % req.alignment || info.offset + info.size > a.blockSize) return false;
    const auto& st = sys.stats();
    PRIMAL_LOG_STREAM(Info, "VT") << "[P0VT] {\"kind\":\"allocation\",\"route\":\"" << route
        << "\",\"point\":\"" << point << "\",\"image\":\"" << (u64)(uintptr_t)atlas->GetNativeImage()
        << "\",\"block\":\"" << (u64)(uintptr_t)info.deviceMemory << "\",\"format\":" << u32(d.format)
        << ",\"side\":" << d.size.x << ",\"memory_type\":" << info.memoryType << ",\"offset\":" << info.offset
        << ",\"requirements\":" << req.size << ",\"alignment\":" << req.alignment
        << ",\"allocation_bytes\":" << info.size << ",\"block_bytes\":" << a.blockSize
        << ",\"registered\":" << st.registered << ",\"resident\":" << st.resident_pages
        << ",\"used\":" << st.pool_pages_used << ",\"capacity\":" << st.pool_pages_total << "}";
    return true;
}

static bool Inspect(const u32* words, const u32* output, u32 id, View view,
                    bool control, bool& collision, std::ostream& row) {
    const auto* table = words + W * W;
    row << ",\"slots\":[";
    u32 used = 0;
    for (u32 p = 0; p < 16; ++p) {
        const u32 e = table[4*p];
        if (table[4*p+1] || table[4*p+2] || table[4*p+3]) return false;
        int slot = -1;
        if (e) {
            const u32 x = (e >> 8) & 2047, y = (e >> 19) & 2047;
            if (pack_pt_entry(x,y) != e || x % 136 || y % 136 || x >= 408 || y >= 408) return false;
            slot = int(x/136 + 3*(y/136));
            if (used & (1u << slot)) return false;
            used |= 1u << slot;
        }
        row << (p ? "," : "") << slot;
    }
    row << "],\"feedback_hash\":\"" << Hash(words, FeedbackBytes) << "\",\"sample_hashes\":[";
    const u32 stride = W / view.pages;
    u32 demand = 0, correct = 0, root = 0, wrong = 0;
    for (u32 j = 0; j < view.pages; ++j) for (u32 i = 0; i < view.pages; ++i) {
        const u32 px = view.x + i, py = view.y + j, p = py * 4 + px;
        const u32 key = pack_feedback(id, 0, px, py);
        bool leaf = true, fallback = true, aliased = p != 0;
        u64 hash = 0xcbf29ce484222325ull;
        for (u32 y = 0; y < stride; ++y) {
            const u32 k = (stride*j + y)*W + stride*i;
            hash = Hash(output + k, stride * sizeof(u32), hash);
            for (u32 x = 0; x < stride; ++x) {
                if (words[k+x] != key) {
                    PRIMAL_LOG_STREAM(Error, "VT") << "[P0VT] feedback index=" << k+x
                        << " got=" << words[k+x] << " expected=" << key;
                    return false;
                }
                const auto color = output[k+x];
                leaf &= Matches(color, p);
                // VTSys_TestSample retains the mip0 fractional tile UV on fallback.
                fallback &= Matches(color, (y*4/stride)*4 + x*4/stride);
                aliased &= Matches(color, 0);
            }
        }
        if (unsigned(leaf) + unsigned(fallback) + unsigned(aliased) != 1) {
            std::ostringstream palette;
            for (u32 y = 0; y < 4; ++y) for (u32 x = 0; x < 4; ++x)
                palette << std::hex << output[(stride*j + y*stride/4)*W + stride*i + x*stride/4] << ' ';
            PRIMAL_LOG_STREAM(Error,"VT") << "[P0VT] unknown payload page=" << p << " samples=" << palette.str();
            return false;
        }
        if (!control && (aliased || leaf != (table[4*p] != 0))) return false;
        if (control && p == 15 && aliased) collision = true;
        row << (demand ? ",\"" : "\"") << hash << "\"";
        demand |= 1u << p;
        if (leaf) correct |= 1u << p;
        if (fallback) root |= 1u << p;
        if (aliased) wrong |= 1u << p;
    }
    row << "],\"demand\":" << demand << ",\"correct\":" << correct
        << ",\"root_pattern\":" << root << ",\"wrong_page_zero\":" << wrong;
    return true;
}

static TestResult Replay(VulkanDevice& vk, const std::vector<u8>& blob, const char* route,
                         const View* views, u32 count) {
    auto* dev = &vk;
    auto& sys = virtual_texture_system::instance();
    vt_config cfg;
    cfg.atlas_size = 512;
    cfg.max_uploads_per_frame = 4;
    cfg.feedback_slots = W * W;
    TEST_ASSERT(sys.initialize(dev, cfg), "initialize fixed atlas");
    // A layout transition alone does not initialize table contents. Define a
    // known invalid table in this fixture before the first root upload.
    utl::vector<u32> empty(u64(cfg.page_table_size) * cfg.page_table_size * 4, 0u);
    auto* pt = vk.GetTexture(sys.page_table_texture());
    TEST_ASSERT(pt && pt->UpdateData(empty.data(), empty.size()*sizeof(u32), 0), "clear page table");
    const u32 id = sys.register_texture(blob.data(), blob.size());
    TEST_ASSERT(id != ~0u && sys.vt_pages_top(id) == 4, "register VTEX");
    TEST_ASSERT(DrivePrefetch(sys, 0, 4, 1) == PrefetchState::Complete, "root uploaded");
    TEST_ASSERT(Allocation(vk, sys, route, "root"), "root allocation");
    sample_pass pass;
    TEST_ASSERT(pass.build(dev, sys.page_table_texture(), sys.atlas_texture(0), sys.feedback_buffer(0)), "pass");
    pass.firstBarrier_ = false; // initialize(), ensure_pool() and the root upload established both layouts.
    BufferDesc d{};
    d.type = BufferType::Raw;
    d.memoryUsage = GPUMemoryUsage::Readback;
    d.name = "VTReplayFeedbackTable";
    d.size = ReadbackBytes;
    const auto rb = dev->CreateBuffer(d);
    TEST_ASSERT(rb != handles::INVALID_RESOURCE, "audit readback");
    const bool control = views == Alias;
    bool collision = false;
    const auto begin = Clock::now();
    const auto now = [&] { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count(); };
    for (u32 f = 0; f < count * Dwell; ++f) {
        const auto v = views[f / Dwell];
        const auto before = sys.stats();
        const auto start = now();
        TEST_ASSERT(pass.dispatch_frame(dev, sys, id, f+4, .25f*v.pages, .25f*v.x, .25f*v.y, 512, rb),
                    "sample and wait for feedback");
        const auto done = now();
        const auto* words = static_cast<const u32*>(dev->MapBuffer(rb, 0, ReadbackBytes));
        const auto* output = static_cast<const u32*>(dev->MapBuffer(pass.outReadback, 0, FeedbackBytes));
        std::ostringstream row;
        row << "{\"kind\":\"sample\",\"route\":\"" << route << "\",\"frame\":" << f
            << ",\"x\":" << v.x << ",\"y\":" << v.y << ",\"pages\":" << v.pages
            << ",\"start_ns\":" << start << ",\"readback_completed_ns\":" << done
            << ",\"resident\":" << before.resident_pages << ",\"used\":" << before.pool_pages_used
            << ",\"capacity\":" << before.pool_pages_total << ",\"pending_counter\":" << before.pending_requests;
        const bool valid = words && output && Inspect(words, output, id, v, control, collision, row);
        if (!valid) PRIMAL_LOG_STREAM(Error,"VT") << "[P0VT] rejected sample " << row.str();
        if (words) dev->UnmapBuffer(rb);
        if (output) dev->UnmapBuffer(pass.outReadback);
        TEST_ASSERT(valid, "GPU feedback, slot mapping and per-pixel payload");
        sys.update(f+4);
        const auto& after = sys.stats();
        row << ",\"feedback_processed\":" << after.feedback_processed - before.feedback_processed
            << ",\"hits\":" << after.feedback_page_hits - before.feedback_page_hits
            << ",\"uploads\":" << after.uploads_this_frame
            << ",\"evictions\":" << after.evictions_total - before.evictions_total << "}";
        PRIMAL_LOG_STREAM(Info, "VT") << "[P0VT] " << row.str();
        TEST_ASSERT(after.pool_pages_total == 9 && after.pool_pages_used <= 9 &&
                    after.feedback_processed - before.feedback_processed == v.pages*v.pages, "feedback and capacity");
        if (f == count * Dwell - 1 || f == Dwell-1 || f == 3*Dwell-1)
            TEST_ASSERT(Allocation(vk, sys, route, f == Dwell-1 ? "low" : f == 3*Dwell-1 ? "high" : "end"), "atlas allocation");
    }
    TEST_ASSERT(control == collision, "independent root collision control");
    TEST_ASSERT(!sys.stats().pending_requests, "fixed route must drain");
    pass.destroy(dev);
    dev->DestroyBuffer(rb);
    sys.release_texture(id);
    sys.update(count * Dwell + 4);
    TEST_ASSERT(Allocation(vk, sys, route, "released"), "fixed atlas after logical release");
    sys.shutdown();
    return TestResult::Passed;
}

static TestResult Run() {
    DeviceFixture fx;
    TEST_ASSERT(fx.Init(), "Vulkan device");
    VkPhysicalDeviceProperties gpu{};
    vkGetPhysicalDeviceProperties(fx.Vulkan().GetNativePhysicalDevice(), &gpu);
    TEST_ASSERT(gpu.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                gpu.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, "hardware VT replay");
    utl::vector<u32> src(u64(512) * 512);
    for (u32 y = 0; y < 512; ++y) for (u32 x = 0; x < 512; ++x)
        src[y*512+x] = Color((y/128)*4 + x/128);
    std::vector<u8> blob; // VTBaker's existing output type.
    TEST_ASSERT(content::vt::bake(reinterpret_cast<const u8*>(src.data()), 512, 512, {}, blob), "bake VTEX");
    PRIMAL_LOG_STREAM(Info, "VT") << "[P0VT] {\"kind\":\"input\",\"rgba_hash\":\""
        << Hash(src.data(), src.size()*sizeof(u32)) << "\",\"vtex_hash\":\"" << Hash(blob.data(), blob.size())
        << "\",\"device_type\":" << u32(gpu.deviceType) << ",\"vendor_id\":" << gpu.vendorID
        << ",\"device_id\":" << gpu.deviceID << ",\"driver_version\":" << gpu.driverVersion << "}";
    TEST_ASSERT(Replay(fx.Vulkan(), blob, "main", Route, 9) == TestResult::Passed, "fixed atlas trajectory");
    TEST_ASSERT(Replay(fx.Vulkan(), blob, "alias", Alias, 2) == TestResult::Passed, "isolated alias control");
    PRIMAL_LOG_STREAM(Info, "VT") << "[P0VTLimit] known_alias_observed=1 full_correctness=0";
    return TestResult::Passed;
}
} // namespace vt_replay

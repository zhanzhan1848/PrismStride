// Real VT worker and queue. This mock never creates a GPU command buffer.
#include "MockStreamingDevice.h"
#include "VTStreamingTest.h"
#include "Common/CoreLogStream.h"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {
using namespace Engine::Test;
using namespace primal::graphics;
using namespace primal::graphics::rhi;
using namespace primal::graphics::vt;
namespace file = primal::content::vt;

#define REQUIRE_VT(expr) do { if (!(expr)) { \
    PRIMAL_LOG_STREAM(Error, "Test") << "[VT queue] line=" << __LINE__ << " failed " << #expr; \
    std::abort(); } } while (false)

struct Device final : MockRHIDeviceForStreaming {
    const std::thread::id owner = std::this_thread::get_id();
    const DeviceInfo& GetDeviceInfo() const override {
        REQUIRE_VT(std::this_thread::get_id() == owner);
        return deviceInfo_;
    }
};

struct Producer final : IVTProducer {
    const std::thread::id owner = std::this_thread::get_id();
    u32 pages{};
    bool produce_page(RHIDeviceBase*, u32, u32 page, u32 layer, ResourceHandle, u32, u32) override {
        REQUIRE_VT(std::this_thread::get_id() == owner);
        REQUIRE_VT(page < 5 && layer == 0 && !(pages & (1u << page)));
        pages |= 1u << page;
        return true;
    }
};

// 256x256, four mip0 pages and one root. The worker reads real BC1 tile
// payloads. No compression library or baker is needed to construct this file.
struct Tiles {
    static constexpr u32 bytes = 34 * 34 * 8;
    file::vtex_header header{};
    std::array<file::vtex_page_index, 5> index{};
    std::array<u8, 5 * bytes> payload{};

    Tiles() {
        std::memcpy(header.magic, "VTEX", 4);
        header.version = file::kVTEXVersion;
        header.width = header.height = 256;
        header.tile_size = 128;
        header.border = 4;
        header.mip_count = 2;
        header.bcn_format = file::bcn_format::BC1_UNorm;
        header.page_count = 5;
        header.index_offset = offsetof(Tiles, index);
        header.bcn_offset = offsetof(Tiles, payload);
        header.bcn_size = sizeof(payload);
        for (u32 i = 0; i < 5; ++i)
            index[i] = {i & 1, (i >> 1) & 1, i >> 2, i * bytes, bytes, 0, 0};
    }
    u32 Register(virtual_texture_system& sys) const {
        const auto id = sys.register_texture(reinterpret_cast<const u8*>(this), sizeof(*this));
        REQUIRE_VT(id != ~0u);
        return id;
    }
};

void CheckStreaming(Device& device, virtual_texture_system& sys, const Tiles& tiles) {
    vt_config cfg;
    cfg.feedback_slots = 16;
    cfg.max_uploads_per_frame = 0; // deterministic: CPU work finishes but no GPU upload is allowed
    REQUIRE_VT(sys.initialize(&device, cfg));

    // A producer at the head of the FIFO must never be popped by the worker.
    // Removing it must wake the worker to decode a following file-backed root.
    Producer blocker;
    const u32 rvt = sys.register_runtime_texture(256, 256, u32(DataFormat::RGBA8_UNorm), &blocker);
    REQUIRE_VT(rvt != ~0u);
    const u32 id = tiles.Register(sys);
    sys.release_texture(rvt);
    REQUIRE_VT(sys.wait_for_streaming(1000) && !blocker.pages);
    sys.update(0);
    REQUIRE_VT(sys.stats().pool_pages_used == 1 && sys.stats().pending_requests > 0);

    for (u32 i = 0; i < 20; ++i) sys.prefetch_rect(id, 0.5f, 0.5f, 1.0f);
    REQUIRE_VT(DrivePrefetch(sys, 1, 10, 5) == PrefetchState::Pending);
    REQUIRE_VT(sys.stats().pool_pages_used == 5 && !sys.stats().resident_pages);
    REQUIRE_VT(sys.stats().pending_requests && !sys.stats().uploads_this_frame);
    sys.release_texture(id);
    sys.update(11);
    REQUIRE_VT(!sys.stats().pool_pages_used && !sys.stats().pending_requests);

    // Release can race CPU decoding. A reused ID must see only its own root.
    for (u32 i = 0; i < 32; ++i) {
        const auto a = tiles.Register(sys);
        sys.prefetch_rect(a, 0.5f, 0.5f, 1.0f);
        sys.release_texture(a);
        const auto b = tiles.Register(sys);
        REQUIRE_VT(a == b && sys.wait_for_streaming(1000));
        sys.update(12 + i);
        REQUIRE_VT(sys.stats().pool_pages_used == 1);
        sys.release_texture(b);
    }
    const auto pending = tiles.Register(sys);
    sys.prefetch_rect(pending, 0.5f, 0.5f, 1.0f);
    sys.shutdown(); // join a worker that may still be decoding
    REQUIRE_VT(!sys.wait_for_streaming(0) && device.bufferStorage_.empty() && !device.doubleDestroy);
}

void CheckProducer(Device& device, virtual_texture_system& sys) {
    vt_config cfg;
    cfg.feedback_slots = 16;
    cfg.max_uploads_per_frame = 2;
    REQUIRE_VT(sys.initialize(&device, cfg));
    Producer producer;
    const auto id = sys.register_runtime_texture(256, 256, u32(DataFormat::RGBA8_UNorm), &producer);
    REQUIRE_VT(id != ~0u);
    // No prefetch: only the pinned root can become resident.
    REQUIRE_VT(DrivePrefetch(sys, 0, 10, 5) == PrefetchState::Incomplete);
    REQUIRE_VT(producer.pages == (1u << 4) && sys.stats().resident_pages == 1);
    REQUIRE_VT(!sys.stats().pending_requests);

    // RVT marks produced pages resident before the throttled page-table
    // uploads complete. A raw resident count alone must not pass the test.
    sys.prefetch_rect(id, 0.5f, 0.5f, 1.0f);
    REQUIRE_VT(DrivePrefetch(sys, 10, 1, 5) == PrefetchState::Pending);
    REQUIRE_VT(sys.stats().resident_pages == 5 && sys.stats().pending_requests > 0);
    sys.prefetch_rect(id, 0.5f, 0.5f, 1.0f);
    REQUIRE_VT(DrivePrefetch(sys, 11, 1, 5) == PrefetchState::Complete);
    REQUIRE_VT(!sys.stats().pending_requests && producer.pages == 31 && sys.stats().producer_pages_produced == 5);
    sys.release_texture(id);
    sys.shutdown(); // also covers shutdown while idle
    REQUIRE_VT(device.bufferStorage_.empty() && !device.doubleDestroy);
}
} // namespace

int main() {
    Device device;
    Tiles tiles;
    auto& sys = virtual_texture_system::instance();
    CheckStreaming(device, sys, tiles);
    CheckProducer(device, sys);
    return 0;
}

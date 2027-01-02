#include "Graphics/RenderPipeline/Modules/SCDDGIIntegrationModule.h"
#include "MockStreamingDevice.h"
#include "Graphics/Utilities/CPUStallAudit.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace prism::graphics {
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); std::abort(); } } while (0)

struct SCDDGIIntegrationTest {
    static constexpr u32 probes = 256;
    using Cards = std::vector<lumen::SurfaceCacheCard>;
    MockRHIDeviceForStreaming device;
    SCDDGIIntegrationModule module;
    SCProbeContribRange* ranges;
    SCProbeCardContrib* entries;

    SCDDGIIntegrationTest() {
        module.device_ = &device;
        module.total_probes_ = probes;
        module.fixed_slots_ = true;
        rhi::BufferDesc desc{};
        desc.size = probes * sizeof(*ranges);
        module.probe_contrib_range_buf_ = device.CreateBuffer(desc);
        ranges = static_cast<SCProbeContribRange*>(device.MapBuffer(module.probe_contrib_range_buf_, 0, desc.size));
        desc.size = probes * SC_MAX_CONTRIBS_PER_PROBE * sizeof(*entries);
        module.flat_contrib_buf_ = device.CreateBuffer(desc);
        entries = static_cast<SCProbeCardContrib*>(device.MapBuffer(module.flat_contrib_buf_, 0, desc.size));
        std::memset(entries, 0xff, desc.size);
    }
    static void Budget(const char* value) {
#ifdef _WIN32
        _putenv_s("PRIMAL_SC_DDGI_REBUILD_BUDGET", value);
#else
        setenv("PRIMAL_SC_DDGI_REBUILD_BUDGET", value, 1);
#endif
    }
    auto& pending() { return module.pending_probe_rebuilds_; }
    void update(const Cards& cards, u32 epoch, float x = 0) {
        CHECK(module.BuildCardProbeAssignment(cards, epoch, {x, 0, 0}, probes, 1, 1.f));
        for (u32 p = 0; p < probes; ++p) {
            CHECK(ranges[p].start == p * SC_MAX_CONTRIBS_PER_PROBE);
            CHECK(ranges[p].count <= SC_MAX_CONTRIBS_PER_PROBE);
            for (u32 i = 0; i < SC_MAX_CONTRIBS_PER_PROBE; ++i) {
                const auto& entry = entries[ranges[p].start + i];
                CHECK(entry.card_index / SC_CARD_BLOCK_COUNT < cards.size());
                const SCProbeCardContrib empty{};
                if (i >= ranges[p].count) CHECK(!std::memcmp(&entry, &empty, sizeof(empty)));
            }
        }
    }
    void compare(const Cards& cards, u32 epoch, float x = 0) {
        SCDDGIIntegrationTest reference;
        reference.update(cards, epoch, x);
        CHECK(reference.pending().empty());
        CHECK(!std::memcmp(ranges, reference.ranges, probes * sizeof(*ranges)));
        CHECK(!std::memcmp(entries, reference.entries, probes * SC_MAX_CONTRIBS_PER_PROBE * sizeof(*entries)));
    }
    void converge(const Cards& cards, u32 epoch) {
        while (!pending().empty()) {
            const auto before = pending().size();
            update(cards, epoch);
            CHECK(pending().size() == before - std::min<std::size_t>(3, before));
        }
        compare(cards, epoch);
    }
    void run() {
        Budget("3");
        Cards cards(360);
        for (u32 i = 0; i < cards.size(); ++i) {
            auto& c = cards[i];
            c.mesh_instance_id = i / 3 + 1; // Several distinct rectangles per owner and face.
            c.axis_direction = 2;
            c.resolution = 64;
            c.center = {float(i % 240), float(i / 240), 3.f, 0.f};
            c.extent = {.45f, .45f, 0, 0};
        }
        auto moving = cards.front();
        moving.mesh_instance_id = 1000;
        moving.center = {0, 0, 1, 0};
        moving.extent = {2, 2, 0, 0};
        cards.insert(cards.begin(), moving);
        update(cards, 1);
        CHECK(pending().empty() && ranges[200].count && ranges[0].count);
        const auto far = entries[ranges[200].start];
        CHECK(entries[0].card_index / SC_CARD_BLOCK_COUNT == 0);
        std::vector<SCProbeCardContrib> old(entries, entries + probes * SC_MAX_CONTRIBS_PER_PROBE);
        cards.erase(cards.begin());
        cpu_stall_audit::RunGuard audit(2);
        update(cards, 2);
        if (cpu_stall_audit::Timing()) {
            CHECK(cpu_stall_audit::state.count == 2);
            CHECK(!std::strcmp(cpu_stall_audit::state.records[1].name, "render.sc_ddgi_queue"));
            CHECK(!std::strcmp(cpu_stall_audit::state.records[0].name, "render.sc_ddgi_repair"));
        }
        audit.Finish();
        // The only dirty rectangle ends at x=2. A global index shift must
        // neither dirty the far probes nor leave any of their old block IDs.
        CHECK(pending().size() == 23 && pending().front() == 3 && pending().back() == 25);
        CHECK(entries[ranges[200].start].card_index + SC_CARD_BLOCK_COUNT == far.card_index);
        for (u32 p = 3; p < probes; ++p) {
            u32 kept = 0;
            for (u32 i = 0; i < SC_MAX_CONTRIBS_PER_PROBE; ++i) {
                auto e = old[ranges[p].start + i];
                if (e.card_index < SC_CARD_BLOCK_COUNT) continue;
                e.card_index -= SC_CARD_BLOCK_COUNT;
                CHECK(!std::memcmp(&entries[ranges[p].start + kept], &e, sizeof(e)));
                ++kept;
            }
            CHECK(kept == ranges[p].count);
        }
        converge(cards, 2);
        cards.insert(cards.begin(), moving);
        update(cards, 3);
        CHECK(pending().size() == 23);
        converge(cards, 3);
        cards.front().center.x = 80;
        update(cards, 4);
        CHECK(!pending().empty());
        cards.erase(cards.begin());
        update(cards, 5);
        converge(cards, 5);
        cards.insert(cards.begin(), moving);
        update(cards, 6);
        CHECK(!pending().empty());
        update(cards, 6, 1);
        CHECK(pending().empty());
        compare(cards, 6, 1);
        cards.erase(cards.begin());
        update(cards, 7, 1);
        CHECK(!pending().empty());
        Budget("0");
        update(cards, 7, 1);
        CHECK(pending().empty());
        compare(cards, 7, 1);
        cards.insert(cards.begin(), moving);
        update(cards, 8, 1);
        CHECK(pending().empty());
        compare(cards, 8, 1);

        // A true permutation can affect equal-weight ties. With the default
        // budget it takes two ticks to revisit all 256 rows.
#ifdef _WIN32
        _putenv_s("PRIMAL_SC_DDGI_REBUILD_BUDGET", "");
#else
        unsetenv("PRIMAL_SC_DDGI_REBUILD_BUDGET");
#endif
        std::swap(cards[3], cards[7]);
        update(cards, 9, 1);
        CHECK(pending().size() == probes - 192);
        update(cards, 9, 1);
        CHECK(pending().empty());
        compare(cards, 9, 1);
        Budget("3");
        cards.erase(cards.begin());
        update(cards, 10, 1);
        CHECK(!pending().empty());
        module.InvalidateAssignment();
        CHECK(pending().empty());
        update(cards, 10, 1);
        compare(cards, 10, 1);

        // With symmetric 3D positions and a fractional center many distinct
        // probes have nearly identical distances. The sort must terminate and
        // deliver each index once in deterministic distance order.
        module.InvalidateAssignment();
        Cards gridCards{moving};
        gridCards[0].center = {.3f, .1f, .7f, 0};
        const math::v3 origin{-4.3f, -1.9f, -3.5f};
        CHECK(module.BuildCardProbeAssignment(gridCards, 11, origin, 8, 4, 1.1f));
        gridCards[0].center.y += .3f;
        CHECK(module.BuildCardProbeAssignment(gridCards, 12, origin, 8, 4, 1.1f));
        CHECK(pending().size() == probes - 3);
        std::vector<bool> seen(probes);
        float last = 0;
        for (u32 p : pending()) {
            CHECK(p < probes && !seen[p]);
            seen[p] = true;
            const float x = origin.x + float(p % 8) * 1.1f - .3f;
            const float y = origin.y + float((p / 8) % 4) * 1.1f - .25f;
            const float z = origin.z + float(p / 32) * 1.1f - .7f;
            const float d = x*x + y*y + z*z;
            CHECK(d + .001f >= last);
            last = d;
        }
    }
};
} // namespace prism::graphics

int main() {
    prism::graphics::SCDDGIIntegrationTest test;
    test.run();
    std::puts("SC DDGI relocation, same-frame repair, budget and full equivalence passed");
}

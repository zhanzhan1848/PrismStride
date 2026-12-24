#pragma once

#include "Graphics/Scene/WorldLightSnapshot.h"
#include "Graphics/RHI/Core/CardSurfaceIdentity.h"
#include <chrono>
#include <ostream>

namespace primal::graphics {

// Opt-in host observations. The test host attaches the receipt to its existing
// FRAME_TIMING line after submission, using the host's source frame and fence.
struct WorldLightProfile {
    using Clock = std::chrono::steady_clock;
    bool enabled{};
    u64 revision{}, records{}, ids{}, shadows{};
    u32 litPoints{};
    u64 input{}, packed{}, table_bytes{}, grid_bytes{}, written{}, reserved{}, grid_version{};
    u64 pack_ns{}, compare_ns{}, table_ns{}, lookup_ns{}, build_ns{}, upload_ns{}, digest_ns{};
    u32 slot{}, budget{}, pages{}, dirty{}, projected{}, overflow{}, capacity{};
    bool geometry{}, sun_only{}, rebuilt{};
    u64 grid_base{}, grid_snapshot{}, retired_bytes{}, metadata_bytes{};
    const char* request{"auto"};
    const char* reason{"none"};
    const char* path{"missing_table"};

    Clock::time_point Start() const { return enabled ? Clock::now() : Clock::time_point{}; }
    static u64 Elapsed(Clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    }

    void Snapshot(std::span<const WorldLightRecord> lights, bool changed) {
        packed = lights.size();
        if (revision && !changed) return;
        const auto start = Clock::now();
        ++revision;
        records = rhi::card_surface_identity::Hash(lights.data(), lights.size_bytes());
        ids = 0xcbf29ce484222325ull;
        shadows = 0;
        litPoints = 0;
        for (const auto& light : lights) {
            ids = rhi::card_surface_identity::Hash(light.identity, sizeof(u32), ids);
            shadows += light.identity[2];
            const auto& c = light.color_intensity;
            litPoints += light.identity[1] == 1 && c.w > 0 && std::max({c.x, c.y, c.z}) > 0;
        }
        digest_ns = Elapsed(start);
    }

    void BeginFrame() {
        // Only the identity of the last unchanged canonical snapshot persists.
        *this = WorldLightProfile{true, revision, records, ids, shadows, litPoints};
    }

    friend std::ostream& operator<<(std::ostream& out, const WorldLightProfile& p) {
        if (!p.enabled) return out;
        return out << " wl_path=" << p.path << " wl_slot=" << p.slot
                   << " wl_input=" << p.input << " wl_packed=" << p.packed
                   << " wl_revision=" << p.revision << " wl_records=" << p.records << " wl_ids=" << p.ids
                   << " wl_geometry=" << int(p.geometry) << " wl_sun_only=" << int(p.sun_only)
                   << " wl_shadows=" << p.shadows << " wl_budget=" << p.budget << " wl_pages=" << p.pages
                   << " wl_dirty=" << p.dirty << " wl_projected=" << p.projected
                   << " wl_table_bytes=" << p.table_bytes << " wl_grid_bytes=" << p.grid_bytes
                   << " wl_written=" << p.written << " wl_reserved=" << p.reserved
                   << " wl_grid_version=" << p.grid_version << " wl_rebuilt=" << int(p.rebuilt)
                   << " wl_overflow=" << p.overflow << " wl_capacity=" << p.capacity
                   << " wl_pack_ns=" << p.pack_ns << " wl_compare_ns=" << p.compare_ns
                   << " wl_digest_ns=" << p.digest_ns << " wl_table_ns=" << p.table_ns
                   << " wl_lookup_ns=" << p.lookup_ns << " wl_build_ns=" << p.build_ns
                   << " wl_upload_ns=" << p.upload_ns
                   << " grid_request=" << p.request << " grid_reason=" << p.reason
                   << " wl_base=" << p.grid_base << " wl_snapshot=" << p.grid_snapshot
                   << " wl_retired_bytes=" << p.retired_bytes << " wl_meta_bytes=" << p.metadata_bytes;
    }
};

} // namespace primal::graphics

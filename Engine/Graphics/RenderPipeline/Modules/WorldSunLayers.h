#pragma once

#include "WorldCascadeResidency.h"
#include "Graphics/RHI/Core/FrameSlotCompletion.h"
#include <span>
#include <cstring>
#include <vector>

namespace prism::graphics {

// The instance upload buffer can be replaced on a pose-only update. Use the
// exact rigid rows it contains instead of tying static depth to its address.
struct SunCaster {
    uint64_t revision{};
    uint32_t entity{}, geometry{}, material{}, first{}, count{}, mapBase{};
    std::array<uint32_t,16> transform{};
    bool operator==(const SunCaster&) const = default;
};

struct SunCasterLayout {
    uint64_t scene{}, generation{};
    std::vector<SunCaster> base;
    std::vector<uint32_t> fixed;
    std::vector<uint8_t> moving;

    // The main view and shadow cascades use the same definition of rigid geometry.
    template<class Snapshot, class Exclude = decltype([](uint32_t) { return false; })>
    void UpdateFromSnapshot(const Snapshot& snapshot, Exclude exclude = {}) {
        const auto instances = snapshot.ActiveInstances();
        std::vector<SunCaster> rows(instances.size());
        std::vector<uint8_t> animated(instances.size());
        for (uint32_t i = 0; i < instances.size(); ++i) {
            const auto& inst = instances[i];
            rows[i] = {snapshot.GeometryRevision(i), inst.entity_id, inst.geometry_id, inst.material_id,
                       inst.cluster_start, inst.cluster_count, inst.cluster_map_base};
            static_assert(sizeof(rows[i].transform) == sizeof(inst.world_matrix));
            std::memcpy(rows[i].transform.data(), &inst.world_matrix, sizeof(inst.world_matrix));
            animated[i] = snapshot.GetSkinPose(inst.entity_id) != nullptr || exclude(inst.entity_id);
        }
        Update(snapshot.GetDepthIdentity()[0], rows, animated);
    }

    // A transformed rigid mesh loses its place in the static layer immediately.
    // Later arrivals (including a live light in a reserved slot) and skins
    // are rendered from current data. No velocity or frame count threshold.
    void Update(uint64_t sceneId, std::span<const SunCaster> rows, std::span<const uint8_t> animated) {
        const bool reset = !generation || scene != sceneId;
        if (reset) {
            scene = sceneId;
            base.assign(rows.begin(), rows.end());
        }
        std::vector<uint32_t> next;
        next.reserve(base.size());
        moving.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            moving[i] = animated[i] || i >= base.size() || !(rows[i] == base[i]);
            if (!moving[i]) next.push_back(static_cast<uint32_t>(i));
        }
        if (reset || next != fixed) ++generation;
        fixed.swap(next);
    }
};

struct SunDepthKey {
    WorldCascadeSource source;
    uint64_t resources{}, materialTable{}, materialRevision{}, elements{};
    bool operator==(const SunDepthKey&) const = default;
};

// Resolve recording and completion separately: abandoning a trailing batch
// can never make the contents of its physical D32 image reusable.
struct SunDepthReceipt {
    SunDepthKey key{};
    uint64_t serial{};
    bool pending{}, submitted{}, waited{};

    void Record(const SunDepthKey& next, uint64_t current) {
        *this = {next, current, true, false, false};
    }
    void Resolve(bool success, uint64_t current) {
        if (!pending) return;
        pending = false;
        submitted = success && serial == current;
    }
    void Complete(bool success) {
        if (success && submitted) waited = true;
        else *this = {};
    }
    bool Reusable(const SunDepthKey& desired, const rhi::FrameSlotCompletion& fences, uint32_t slot) const {
        return submitted && (waited || fences.CanReuse(slot, serial)) &&
               key.source.sceneEpoch && key.source.geometryDigest && key == desired;
    }
};

} // namespace prism::graphics

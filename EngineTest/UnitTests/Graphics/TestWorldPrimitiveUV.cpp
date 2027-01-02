#include "Graphics/Scene/WorldSurfaceGeometry.h"

#include <array>
#include <algorithm>
#include <bit>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace prism;
using namespace prism::graphics;
using Asset = rhi::RHIMeshAsset;

void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::shared_ptr<Asset> Triangle(u32 stride, u32 width, float u) {
    auto m = std::make_shared<Asset>();
    m->index_size = width;
    m->num_vertices = m->num_indices = 3;
    m->index_buffer.resize(3 * width);
    m->element_buffer.resize(3 * stride);
    const float pos[]{0,0,0, 1,0,0, 0,1,0};
    m->position_buffer.resize(sizeof(pos));
    std::memcpy(m->position_buffer.data(), pos, sizeof(pos));
    for (u32 i = 0; i < 3; ++i) {
        std::memcpy(m->index_buffer.data() + width*i, &i, width);
        const float uv[]{u + i, .25f*i};
        std::memcpy(m->element_buffer.data() + stride*(i+1) - sizeof(uv), uv, sizeof(uv));
    }
    return m;
}

struct Scene {
    std::vector<InstanceData> instances;
    std::array<std::shared_ptr<const Asset>, 3> assets;
    std::array<WorldSurfaceMaterial, 3> sources;
    std::unordered_map<id::id_type, std::vector<id::id_type>> parts;
    SkinPose skin;

    const auto& ActiveInstances() const { return instances; }
    const SkinPose* GetSkinPose(id::id_type entity) const {
        return entity == 11 && !skin.positions.empty() ? &skin : nullptr;
    }
    bool Build(WorldPrimitiveUV& table, bool enabled, size_t reserved = 0) const {
        return BuildWorldSurfaceGeometry(*this, parts, table, enabled,
            [&](u32 id) { return id < sources.size() ? &sources[id] : nullptr; },
            [&](const InstanceData& inst) { return assets[inst.geometry_id]; }, reserved);
    }
    void Add(u32 id, u32 material) {
        auto& inst = instances.emplace_back();
        inst.entity_id = 10 + id;
        inst.geometry_id = id;
        inst.material_id = material;
        inst.world_matrix = rhi::math::MatrixIdentity();
    }
};

struct Slot {
    std::vector<u32> buffer;
    u64 revision{};
    size_t Upload(const WorldPrimitiveUV& table) {
        if (table.words.size() > buffer.size()) {
            buffer.assign(table.words.size(), 0u);
            revision = 0;
        }
        const auto bytes = table.Upload(buffer.data(), revision);
        Require(std::equal(table.words.begin(), table.words.end(), buffer.begin()), "slot content mismatch");
        return bytes;
    }
};

void Test() {
    Scene scene;
    scene.assets = {Triangle(20, 2, .125f), Triangle(24, 4, .25f), Triangle(20, 4, .375f)};
    scene.Add(0, 0);
    scene.Add(1, 1);
    scene.parts[10] = {11};
    WorldPrimitiveUV current;
    Slot slots[3];
    auto verify = [&](u32 hits) {
        WorldPrimitiveUV reference;
        Require(scene.Build(reference, false) && scene.Build(current, true), "failed to build a valid scene");
        Require(reference.words == current.words, "UV/header/emitter mismatch");
        Require(current.hits == hits, "unexpected UV cache hits");
    };

    verify(0);
    Require(current.misses == 2 && current.rebuilt_bytes == 48 && current.words[11] == 2, "cold geometry");
    Require(std::bit_cast<float>(current.words[12]) == .125f &&
            std::bit_cast<float>(current.words[15]) == .75f, "UV order and V flip");
    for (auto& slot : slots) Require(slot.Upload(current) == 96, "cold slot");
    {
        WorldPrimitiveUV reserved, reference;
        Slot resident;
        for (int step = 0; step < 6; ++step) {
            if (step % 2) scene.Add(2, step == 3 ? 0 : 99);
            else scene.instances.resize(2);
            Require(scene.Build(reserved, true, 3) && scene.Build(reference, false, 3) &&
                    reserved.words == reference.words && reserved.words[1] == scene.instances.size(),
                    "reserved UV slot identity");
            const auto copied = resident.Upload(reserved);
            if (step == 1 || step == 2 || step == 5)
                Require(copied == 64 && reserved.hits == 2, "transient changed resident static UVs");
        }
        scene.instances.resize(2);
    }
    scene.instances[1].world_matrix = rhi::math::MatrixTranslation({4, 5, 6});
    scene.instances[0].material_id = 2;
    scene.sources[2].values.masked = true;
    scene.parts.clear();
    verify(2);
    Require(current.words[4] == 2 && current.words[11] == 0 && current.reused_bytes == 48, "stale header");
    Require(slots[0].Upload(current) == 48, "expected header-only update");

    scene.sources[1].values.emission = {2, 0, 0};
    verify(2);
    Require(current.words[2] == 1 && current.words[11] == 1, "missing emitter");
    Require(slots[0].Upload(current) == 160, "grown buffer needs fresh UVs");
    const auto beforeMotion = current.words;
    scene.skin.positions = {0,0,0, 1,0,0, 0,.5f,0};
    verify(2);
    Require(current.words != beforeMotion && current.words[2] == 1, "stale skinned emitter");
    Require(slots[0].Upload(current) == 112, "expected header and emitter bytes");
    scene.Add(2, 0);
    verify(2);
    Require(current.misses == 1 && current.reused_bytes == 48 && current.words[2] == 1,
            "appending should only rebuild the new mesh");
    Require(slots[0].Upload(current) == 200, "rebased payload needs a full upload");
    scene.instances.pop_back();
    verify(2);
    Require(current.misses == 0 && slots[0].Upload(current) == 160, "shrinking with emitter");
    Require(slots[0].Upload(current) == 112, "rebased slot not resident");
    scene.skin.positions[7] = 4;
    verify(2);
    Require(current.words[2] == 0 && current.words[11] == 0, "emitter area limit");
    Require(slots[0].Upload(current) == 48, "emitter removal");

    // Keep the public ID, stride and lengths fixed. Only the immutable asset changes.
    auto replacement = Triangle(20, 2, .125f);
    std::swap(replacement->index_buffer[0], replacement->index_buffer[2]);
    scene.assets[0] = replacement;
    verify(1);
    Require(std::bit_cast<float>(current.words[12]) == 1.125f, "stale indices");
    Require(slots[1].Upload(current) == 96, "stale slot with unchanged size");
    scene.assets[0] = Triangle(20, 2, .75f);
    verify(1);
    Require(slots[0].Upload(current) == 96, "intervening revision");
    slots[0].revision = 0;
    Require(slots[0].Upload(current) == 96, "slot reallocation");

    scene.Add(2, 99); // An instance with no surface source still shifts the UV payload.
    verify(2);
    Require(current.misses == 0 && slots[2].Upload(current) == 112, "skipped append");
    scene.instances[2].material_id = 0;
    verify(2);
    slots[2].Upload(current);
    std::swap(scene.instances[0], scene.instances[2]);
    verify(1);
    slots[2].Upload(current);
    scene.instances[0].material_id = 99;
    verify(0);
    slots[2].Upload(current);
    scene.instances.erase(scene.instances.begin());
    verify(0);

    // Partially written ranges after a failed refresh cannot count as cached.
    const auto live = scene.assets[0];
    auto bad = Triangle(20, 2, .75f);
    bad->index_buffer[4] = 3;
    scene.assets[0] = bad;
    Require(!scene.Build(current, true), "bad index accepted");
    scene.assets[0] = live;
    verify(0);
    slots[2].Upload(current);
    scene.skin.positions.pop_back();
    Require(!scene.Build(current, true), "stale pose accepted");
    scene.skin.positions.clear();
    verify(0);
    Require(scene.Build(current, false), "reference fallback failed");
    verify(0);
    scene.instances.clear();
    verify(0);
    Require(current.words.size() == 4 && slots[2].Upload(current) == 16, "empty scene");
    scene.Add(0, 0);
    verify(0);
    scene.Add(1, 0);
    scene.Add(2, 0);
    verify(1);
    Require(current.rebuilt_bytes == 48, "grow past the previous payload");
    scene.instances.resize(1);
    verify(1);
    scene.Add(1, 0);
    std::swap(scene.instances[0], scene.instances[1]);
    verify(0); // Rebase must not bypass immutable mesh checks.
    slots[2].Upload(current);
}
}

int main() {
    try { Test(); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}

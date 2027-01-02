#pragma once

#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/Scene/WorldPrimitiveUV.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include "Graphics/Scene/WorldSurfaceMaterial.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>
#include <unordered_map>

namespace prism::graphics {

// Instance identity and primitive identity come directly from the current
// scene TLAS and the unsorted source index buffer, independent of BLAS order.
template<class Snapshot, class MaterialLookup, class MeshLookup>
inline bool BuildWorldSurfaceGeometry(const Snapshot& scene,
                                      const std::unordered_map<id::id_type, std::vector<id::id_type>>& meshParts,
                                      WorldPrimitiveUV& table, bool cacheUV,
                                      MaterialLookup material, MeshLookup asset, size_t reservedRecords = 0) {
    auto& words = table.words;
    const auto& instances = scene.ActiveInstances();
    constexpr size_t maxWords = (128ull << 20) / sizeof(u32);
    // Keep the packed UV offsets stable when a reserved transient slot is
    // activated. Only the live prefix is addressable via words[1].
    const auto records = std::max<size_t>(instances.size(), reservedRecords);
    if (records > (maxWords - 4) / 4) return false;
    size_t cursor = 4 + 4 * records;
    if (cacheUV) {
        table.Begin(records);
        for (size_t i = instances.size(); i < records; ++i) table.Skip(u32(i));
        if (words.size() < cursor) words.resize(cursor);
        std::fill_n(words.begin(), cursor, 0u);
    } else {
        table.Invalidate();
        words.assign(cursor, 0);
    }
    words[0] = 0x53555631u;
    words[1] = u32(instances.size());
    std::vector<u32> emitters; // 16 words per luminous triangle (owner, primitive, material, positions, area)
    // Bit 0 identifies explicit mesh emitters. Higher bits carry the TLAS
    // ordinal of a model's primary part for analytic rectangle ownership.
    if (!meshParts.empty()) {
        std::unordered_map<id::id_type, u32> ordinal;
        for (u32 i = 0; i < instances.size(); ++i) ordinal.emplace(instances[i].entity_id, i);
        for (const auto& [entity, children] : meshParts) {
            const auto parent = ordinal.find(entity);
            if (parent == ordinal.end()) continue;
            for (auto child : children) {
                const auto part = ordinal.find(child);
                if (part != ordinal.end()) words[4 + 4 * part->second + 3] = (parent->second + 1) << 1;
            }
        }
    }
    for (u32 i = 0; i < instances.size(); ++i) {
        const auto& inst = instances[i];
        const size_t record = 4 + 4 * i;
        words[record] = inst.material_id;
        const auto source = material(inst.material_id);
        if (!source) {
            if (cacheUV) table.Skip(i);
            continue;
        }
        const auto meshOwner = asset(inst);
        if (!meshOwner) return false;
        const auto& mesh = *meshOwner;
        if (!mesh.num_vertices || mesh.num_indices % 3 || (mesh.index_size != 2 && mesh.index_size != 4) ||
            mesh.index_buffer.size() != size_t(mesh.num_indices) * mesh.index_size ||
            mesh.element_buffer.size() % mesh.num_vertices) return false;
        const size_t stride = mesh.element_buffer.size() / mesh.num_vertices;
        if (stride != 20 && stride != 24) return false;
        if (cursor + 2ull * mesh.num_indices > maxWords) return false;
        const auto first = u32(cursor);
        cursor += 2ull * mesh.num_indices;
        words[record + 1] = first;
        words[record + 2] = mesh.num_indices / 3;
        const auto& emission = source->values.emission;
        const bool luminous = source->values.strength * *std::max_element(emission.begin(), emission.end()) >= 1.f;
        // Ranges are processed in increasing address order. A hit at the
        // same offset cannot overlap any header or UVs written this frame.
        const bool reuse = cacheUV && table.Reuse(i, meshOwner, first, 2u * mesh.num_indices);
        if (reuse && !luminous) continue;
        if (cacheUV && words.size() < cursor) words.resize(cursor);
        if (luminous && mesh.position_buffer.size() != size_t(mesh.num_vertices) * 12) return false;
        const auto* pose = luminous ? scene.GetSkinPose(inst.entity_id) : nullptr;
        if (pose && pose->positions.size() != size_t(mesh.num_vertices) * 3) return false;
        const size_t firstEmitter = emitters.size();
        float totalArea = 0.f;
        math::v3 triangle[3]{};
        for (u32 k = 0; k < mesh.num_indices; ++k) {
            u32 vertex = 0;
            std::memcpy(&vertex, mesh.index_buffer.data() + size_t(k) * mesh.index_size, mesh.index_size);
            if (vertex >= mesh.num_vertices) return false;
            if (luminous) {
                float xyz[3];
                if (pose) std::copy_n(pose->positions.data() + size_t(vertex) * 3, 3, xyz);
                else std::memcpy(xyz, mesh.position_buffer.data() + size_t(vertex) * 12, sizeof(xyz));
                triangle[k%3] = rhi::math::TransformPoint(inst.world_matrix,{xyz[0],xyz[1],xyz[2]});
                if (k%3 == 2) {
                    const auto e1 = triangle[1] - triangle[0];
                    const auto e2 = triangle[2] - triangle[0];
                    const float area = .5f * rhi::math::Length(rhi::math::Cross(e1,e2));
                    if (!std::isfinite(area)) return false;
                    totalArea += area;
                    if (area > 0 && totalArea <= 1.f) {
                        emitters.insert(emitters.end(), {i, k/3, inst.material_id, std::bit_cast<u32>(area)});
                        for (const auto& p : {triangle[0], e1, e2})
                            emitters.insert(emitters.end(),{std::bit_cast<u32>(float(p.x)), std::bit_cast<u32>(float(p.y)),
                                                            std::bit_cast<u32>(float(p.z)), 0});
                    }
                }
            }
            if (reuse) continue;
            float uv[2];
            std::memcpy(uv, mesh.element_buffer.data() + vertex * stride + stride - sizeof(uv), sizeof(uv));
            if (!std::isfinite(uv[0]) || !std::isfinite(uv[1])) return false;
            // Match CardCapture and the GBuffer vertex stage before UV tiling.
            uv[1] = 1.f - uv[1];
            if (cacheUV) std::memcpy(words.data() + first + 2ull * k, uv, sizeof(uv));
            else for (float f : uv) words.push_back(std::bit_cast<u32>(f));
        }
        // Classify by the total world-space area of this mesh. All faces of
        // a luminaire share one estimator, including back faces of thin shells.
        if (totalArea > 1.f) emitters.resize(firstEmitter);
        else if (emitters.size() != firstEmitter) words[record+3] |= 1;
    }
    if (cursor + emitters.size() > maxWords) return false;
    if (cacheUV) words.resize(cursor);
    words[2] = u32(emitters.size()/16);
    words[3] = u32(words.size());
    words.insert(words.end(), emitters.begin(), emitters.end());
    if (cacheUV) table.Publish();
    return true;
}

} // namespace prism::graphics

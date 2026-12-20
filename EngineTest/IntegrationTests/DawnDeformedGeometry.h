#pragma once

#include "Engine/Graphics/Utilities/GeometryFirstHit.h"
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace primal::tests::dawn_sponza {

struct DeformedMesh {
    u32 owner;
    std::span<const u32> indices;
    std::span<const std::byte> vertices; // World-space float3 at offset zero. Empty disables this mesh.
    u32 stride;
    u32 albedo{0}; // Linear RGB8, 0x00BBGGRR.
};

// SceneBVH appends unique BLASes in input order, but reorders TLAS leaves.
// Keep the topology and primitive IDs fixed so all passes can retain their
// bindings. Only the two packed suffixes and the small TLAS need uploading.
class DeformedGeometry {
    using Scene = graphics::ray_geometry::SceneBVH;
    using Node = graphics::ray_geometry::Node;
    struct Range { u32 owner, root, first, count; };

public:
    bool Initialize(const Scene& scene, std::span<const DeformedMesh> meshes) {
        *this = {};
        if (meshes.empty() || meshes.size() > scene.instances.size() || scene.top.empty() ||
            scene.bottom.size() > ~0u || scene.triangles.size() > ~0u) return false;
        for (size_t j = 0; j < scene.top.size(); ++j) {
            const auto& link = scene.top[j].links;
            if (link[3]) {
                if (link[3] != 1 || link[2] >= scene.instances.size()) return false;
            } else if (!ForwardChildren(scene.top[j], j, scene.top.size())) return false;
        }
        std::vector<Range> ranges(meshes.size());
        auto end = u32(scene.bottom.size()), first = u32(scene.triangles.size());
        for (size_t i = meshes.size(); i-- > 0;) {
            const auto& mesh = meshes[i];
            const auto it = std::find_if(scene.instances.begin(), scene.instances.end(),
                [&](const auto& instance) { return instance.instance_id == mesh.owner; });
            if (it == scene.instances.end() || it->root >= end || !Valid(mesh)) return false;
            for (u32 r = 0; r < 3; ++r) for (u32 c = 0; c < 4; ++c)
                if (it->inverse_rows[r][c] != float(r == c)) return false;

            // Each animated mesh must own a complete, unshared BLAS. Export
            // stores the original (pre-partition) primitive ID in a.w.
            if (mesh.indices.size() / 3 > first) return false;
            const u32 count = u32(mesh.indices.size() / 3);
            first -= count;
            std::vector<bool> seen(count);
            u32 covered = 0;
            for (u32 j = it->root; j < end; ++j) {
                const auto& link = scene.bottom[j].links;
                if (!link[3]) {
                    if (!ForwardChildren(scene.bottom[j], j, end)) return false;
                    continue;
                }
                if (link[2] < first || link[3] > count || link[2] - first > count - link[3]) return false;
                for (u32 k = 0; k < link[3]; ++k) {
                    const u32 id = std::bit_cast<u32>(scene.triangles[link[2] + k].a[3]);
                    if (id >= count || seen[id]) return false;
                    seen[id] = true;
                    ++covered;
                }
            }
            if (covered != count) return false;
            ranges[i] = {mesh.owner, it->root, first, count};
            end = it->root;
        }
        size_t dynamicCount = 0;
        for (const auto& instance : scene.instances) {
            if (instance.root >= scene.bottom.size()) return false;
            if (instance.root >= end) ++dynamicCount;
        }
        if (dynamicCount != meshes.size()) return false;
        ranges_ = std::move(ranges);
        nodeCount_ = u32(scene.bottom.size());
        return true;
    }

    u32 FirstNode() const { return ranges_.empty() ? 0 : ranges_.front().root; }
    u32 FirstTriangle() const { return ranges_.empty() ? 0 : ranges_.front().first; }

    // CPU capture verification must check the posed triangles, not the
    // immutable mesh used to build the original topology.
    std::span<const graphics::ray_geometry::Triangle> Triangles(const Scene& scene, u32 owner) const {
        for (const auto& range : ranges_) if (range.owner == owner)
            return std::span(scene.triangles).subspan(range.first, range.count);
        return {};
    }

    // Must refer to the same scene with its original links and primitive IDs.
    bool Refit(Scene& scene, std::span<const DeformedMesh> meshes) const {
        if (ranges_.empty() || meshes.size() != ranges_.size() || scene.bottom.size() != nodeCount_ ||
            scene.triangles.size() != ranges_.back().first + ranges_.back().count) return false;
        for (size_t i = 0; i < meshes.size(); ++i)
            if (meshes[i].owner != ranges_[i].owner || meshes[i].indices.size() != 3ull * ranges_[i].count ||
                !Valid(meshes[i])) return false;

        // Both engine builders emit parents before their children. Accumulate
        // bounds from the actual vertices, before rounding them into edges.
        u32 end = nodeCount_;
        for (size_t i = meshes.size(); i-- > 0;) {
            const auto& mesh = meshes[i];
            while (end > ranges_[i].root) {
                Node& node = scene.bottom[--end];
                const auto& link = node.links;
                if (!link[3]) {
                    Merge(node, scene.bottom[link[0]], scene.bottom[link[1]]);
                    continue;
                }
                for (u32 k = 0; k < link[3]; ++k) {
                    auto& tri = scene.triangles[link[2] + k];
                    const u32 id = std::bit_cast<u32>(tri.a[3]);
                    // Exact integer in f32. Zero remains reserved for static surface-cache hits.
                    tri.e1[3] = float(1u + (mesh.albedo & 0x00ffffffu));
                    float p[3][3]{};
                    if (!mesh.vertices.empty()) for (u32 v = 0; v < 3; ++v) {
                        const size_t offset = size_t(mesh.indices[3 * size_t(id) + v]) * mesh.stride;
                        std::memcpy(p[v], mesh.vertices.data() + offset, sizeof(p[v]));
                    }
                    for (u32 axis = 0; axis < 3; ++axis) {
                        const float a = p[0][axis], b = p[1][axis], c = p[2][axis];
                        tri.a[axis] = a;
                        tri.e1[axis] = b - a;
                        tri.e2[axis] = c - a;
                        // Match the padding used by BVH::UpdateNodeBounds.
                        const float lo = std::min(a, std::min(b, c)) - 1e-5f;
                        const float hi = std::max(a, std::max(b, c)) + 1e-5f;
                        node.lo[axis] = k ? std::min(node.lo[axis], lo) : lo;
                        node.hi[axis] = k ? std::max(node.hi[axis], hi) : hi;
                    }
                }
            }
        }
        for (auto it = scene.top.rbegin(); it != scene.top.rend(); ++it) {
            const auto& link = it->links;
            if (!link[3]) Merge(*it, scene.top[link[0]], scene.top[link[1]]);
            else {
                const auto root = scene.instances[link[2]].root;
                if (root >= FirstNode()) Merge(*it, scene.bottom[root], scene.bottom[root]);
            }
        }
        return true;
    }

private:
    static bool ForwardChildren(const Node& node, size_t parent, size_t end) {
        const auto& link = node.links;
        return link[0] > parent && link[0] < end && link[1] > parent && link[1] < end && link[0] != link[1];
    }

    static bool Valid(const DeformedMesh& mesh) {
        if (mesh.indices.empty() || mesh.indices.size() % 3 || mesh.stride < 12 ||
            mesh.vertices.size() % mesh.stride) return false;
        if (mesh.vertices.empty()) return true;
        const size_t count = mesh.vertices.size() / mesh.stride;
        for (u32 v : mesh.indices) if (v >= count) return false;
        // Check bits even with fast-math, allowing room for finite edge differences.
        constexpr auto limit = std::bit_cast<u32>(std::numeric_limits<float>::max() * .5f);
        for (size_t i = 0; i < mesh.vertices.size(); i += mesh.stride) {
            u32 xyz[3];
            std::memcpy(xyz, mesh.vertices.data() + i, sizeof(xyz));
            for (u32 bits : xyz) if ((bits & 0x7fffffffu) > limit) return false;
        }
        return true;
    }

    static void Merge(Node& node, const Node& a, const Node& b) {
        for (u32 k = 0; k < 3; ++k) {
            node.lo[k] = std::min(a.lo[k], b.lo[k]);
            node.hi[k] = std::max(a.hi[k], b.hi[k]);
        }
    }

    std::vector<Range> ranges_;
    u32 nodeCount_ = 0;
};

} // namespace primal::tests::dawn_sponza

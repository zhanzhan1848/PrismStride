#include "StaticDagFile.h"
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>

namespace prism::graphics::nanite {
namespace {
struct Header {
    u32 magic, version, vertices, meshlets, nodes, groups, clusters, indices, bytes, levels;
    u64 fingerprint;
};
static_assert(sizeof(Header) == 48 && offsetof(Header, fingerprint) == 40);

u64 Fingerprint(const rhi::RHIMeshAsset& mesh, u32 stride) {
    u64 hash = 14695981039346656037ull;
    const auto append = [&](const auto& v) {
        const auto bytes = std::as_bytes(std::span(v.data(), size_t(v.size())));
        for (auto b : bytes) hash = (hash ^ std::to_integer<u8>(b)) * 1099511628211ull;
    };
    append(mesh.position_buffer);
    // Parent simplification depends on normals and UV seams.
    append(std::span(&stride, 1));
    append(mesh.element_buffer);
    append(mesh.meshlet_vertices);
    append(mesh.meshlet_triangles);
    return hash;
}

// Engine builds with fast math. Check exponent bits before doing arithmetic.
bool Valid(float value) {
    return (std::bit_cast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}
bool Valid3(const float (&p)[3]) { return Valid(p[0]) && Valid(p[1]) && Valid(p[2]); }

bool MatchesSource(const StaticDagFile& dag, const StaticDagFile::Cluster& c,
                   const rhi::RHIMeshAsset& mesh) {
    // Reconstruct every source primitive in raster order. A matching file
    // name alone is insufficient, even with identical vertex and index data.
    const u32 first = c.material_slot;
    u32 j = 0;
    for (u32 i = first; i < first + 3 && i < mesh.meshlets.size(); ++i) {
        const auto& m = mesh.meshlets[i];
        if (!m.triangle_count || m.triangle_count > 21 || !m.vertex_count || m.vertex_count > 64 ||
            u64(m.vertex_offset) + m.vertex_count > mesh.meshlet_vertices.size() ||
            u64(m.triangle_offset) + 3 * m.triangle_count > mesh.meshlet_triangles.size()) return false;
        for (u32 k = 0; k < 3 * m.triangle_count; ++k, ++j) {
            const u32 source = mesh.meshlet_triangles[m.triangle_offset + k];
            if (source >= m.vertex_count || j >= 3 * c.triangle_count) return false;
            const u32 local = dag.triangles[c.triangle_offset + j];
            if (mesh.meshlet_vertices[m.vertex_offset + source] != dag.vertices[c.vertex_offset + local])
                return false;
        }
    }
    return j == 3 * c.triangle_count;
}

bool ValidateCut(const StaticDagFile& dag, const Header& h, const rhi::RHIMeshAsset& mesh) {
    std::vector<u8> anchors((h.meshlets + 2) / 3), refined(h.groups);
    u32 next = 0, vertex = 0, tri = 0;
    for (u32 i = 0; i < h.groups; ++i) {
        const auto& g = dag.groups[i];
        if (!g.cluster_count || g.first_cluster != next || g.cluster_count > h.clusters - next ||
            g.depth >= h.levels || (i && g.depth < dag.groups[i - 1].depth) ||
            !Valid3(g.lod_center) || !Valid(g.lod_radius) || g.lod_radius < 0 ||
            !Valid(g.simplified_error) || g.simplified_error < 0) return false;
        for (u32 k = 0; k < g.cluster_count; ++k) {
            const auto& c = dag.clusters[next++];
            if (c.group_id != i || c.vertex_offset != vertex || c.triangle_offset != tri ||
                !c.vertex_count || c.vertex_count > 192 || !c.triangle_count || c.triangle_count > 64 ||
                c.vertex_count > h.indices - vertex || 3 * c.triangle_count > h.bytes - tri ||
                !Valid3(c.bounds_center) || !Valid(c.bounds_radius) || c.bounds_radius < 0 ||
                bool(c.flags & 1u) != (g.depth == 0) ||
                bool(c.flags & 2u) != (g.simplified_error == FLT_MAX)) return false;
            for (u32 j = 0; j < c.vertex_count; ++j)
                if (dag.vertices[vertex + j] >= h.vertices) return false;
            for (u32 j = 0; j < 3 * c.triangle_count; ++j)
                if (dag.triangles[tri + j] >= c.vertex_count) return false;
            vertex += c.vertex_count;
            tri += (3 * c.triangle_count + 3) & ~3u;
            if (!g.depth) {
                const u32 anchor = c.material_slot;
                if (c.refined_group_id != UINT32_MAX || anchor >= h.meshlets || anchor % 3 ||
                    anchors[anchor/3]++ || !MatchesSource(dag, c, mesh)) return false;
            } else {
                if (c.material_slot != UINT32_MAX || c.refined_group_id >= i) return false;
                const auto& finer = dag.groups[c.refined_group_id];
                if (finer.depth + 1 != g.depth || finer.simplified_error > g.simplified_error) return false;
                refined[c.refined_group_id] = 1;
            }
        }
    }
    for (u32 i = 0; i < h.groups; ++i)
        if (bool(refined[i]) != (dag.groups[i].simplified_error < FLT_MAX)) return false;
    return next == h.clusters && vertex == h.indices && tri == h.bytes &&
           dag.groups.back().depth + 1 == h.levels &&
           std::find(anchors.begin(), anchors.end(), 0) == anchors.end();
}

bool ValidateBvh(const StaticDagFile& dag) {
    // Packed references must form a forward-only tree rooted at node zero.
    // Leaves cover disjoint spans, including all simplified parent clusters.
    std::vector<u8> depth(dag.nodes.size()), covered(dag.clusters.size());
    depth[0] = 1;
    for (u32 i = 0; i < dag.nodes.size(); ++i) {
        if (!depth[i] || depth[i] > 16) return false;
        bool populated = false;
        for (const auto& child : dag.nodes[i].children) {
            const u32 ref = child.child_ref;
            if (ref == UINT32_MAX) continue;
            populated = true;
            if (!Valid3(child.box_center) || !Valid3(child.box_extent) ||
                !Valid3(child.lod_center) || !Valid(child.lod_radius) || child.lod_radius < 0 ||
                !Valid(child.max_parent_lod_error) || child.max_parent_lod_error < 0) return false;
            if (ref & 0x80000000u) {
                const u32 first = ref & 0xffffffu, count = (ref >> 24) & 127u;
                if (!count || first + count > covered.size()) return false;
                for (u32 j = first; j < first + count; ++j)
                    if (covered[j]++ || dag.clusters[j].group_id != dag.clusters[first].group_id) return false;
            } else {
                if (ref <= i || ref >= depth.size() || depth[ref]) return false;
                depth[ref] = depth[i] + 1;
            }
        }
        if (!populated) return false;
    }
    return std::find(covered.begin(), covered.end(), 0) == covered.end();
}
} // namespace

bool StaticDagFile::Load(const char* directory, const rhi::RHIMeshAsset& mesh, bool locatePayload) {
    *this = {};
    if (std::endian::native != std::endian::little || !directory || !*directory ||
        mesh.meshlets.empty() || mesh.meshlets.size() > (1u << 20) || mesh.position_buffer.empty() ||
        mesh.position_buffer.size() % 12 || mesh.meshlet_vertices.empty() || mesh.meshlet_triangles.empty())
        return false;

    const auto vertexCount = mesh.position_buffer.size() / 12;
    const auto stride = mesh.element_buffer.size() / vertexCount;
    if ((stride != 20 && stride != 24) || stride * vertexCount != mesh.element_buffer.size())
        return false;
    const auto key = Fingerprint(mesh, u32(stride));
    char filename[24];
    std::snprintf(filename, sizeof(filename), "%016llx.pdag", static_cast<unsigned long long>(key));
    std::ifstream file(std::filesystem::path(directory) / filename, std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    if (length < std::streamoff(sizeof(Header)) || length > (256 << 20)) return false;
    file.seekg(0);
    Header h{};
    if (!file.read(reinterpret_cast<char*>(&h), sizeof(h)) || h.magic != 0x31474450 || h.version != 1 ||
        h.fingerprint != key || h.vertices != mesh.position_buffer.size() / 12 ||
        h.meshlets != mesh.meshlets.size() || !h.clusters || h.clusters > h.meshlets ||
        !h.nodes || h.nodes > h.clusters || !h.groups || h.groups > h.clusters ||
        !h.levels || h.levels > 32 || !h.indices || h.indices > 192ull * h.clusters ||
        !h.bytes || h.bytes % 4 || h.bytes > 192ull * h.clusters) return false;
    const u64 required = sizeof(Header) + u64(h.nodes) * sizeof(Node) + u64(h.groups) * sizeof(Group) +
                         u64(h.clusters) * sizeof(Cluster) + 4ull * h.indices + h.bytes;
    if (required != u64(std::streamoff(length))) return false;

    StaticDagFile candidate;
    const auto read = [&](auto& dst, u32 count) {
        dst.resize(count);
        return bool(file.read(reinterpret_cast<char*>(dst.data()), std::streamsize(sizeof(dst[0]) * count)));
    };
    if (!read(candidate.nodes, h.nodes) || !read(candidate.groups, h.groups) ||
        !read(candidate.clusters, h.clusters) || !read(candidate.vertices, h.indices) ||
        !read(candidate.triangles, h.bytes) || !ValidateCut(candidate, h, mesh) || !ValidateBvh(candidate))
        return false;
    if (locatePayload) {
        candidate.payloadOffset = std::streamoff(length) - h.bytes - 4ll * h.indices;
        candidate.payload = std::filesystem::path(directory) / filename;
    }
    *this = std::move(candidate);
    return true;
}

} // namespace prism::graphics::nanite

// Cook one exact, ordered material stream per Player mesh. The primary asset,
// positions and vertex attributes remain owned by the regular scene loader.
#include "modules/cluster_dag/ClusterDag.h"
#include "Reader.h"
#include "Common/CoreLogStream.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <exception>

namespace {
namespace fs = std::filesystem;
using namespace prism::tools;
using namespace prism::tools::cluster_dag;
static_assert(std::endian::native == std::endian::little);

using namespace prism::tools::static_dag;

struct Header {
    u32 magic{0x31474450}, version{1};
    u32 vertices{}, meshlets{}, nodes{}, groups{}, clusters{}, indices{}, bytes{}, levels{};
    u64 fingerprint{14695981039346656037ull};
    void hash(const u8* bytes, size_t length) {
        for (size_t i = 0; i < length; ++i) fingerprint = (fingerprint ^ bytes[i]) * 1099511628211ull;
    }
};
static_assert(sizeof(Header) == 48 && offsetof(Header, fingerprint) == 40);

struct Source {
    Header header;
    ProcessableMesh mesh;
    std::vector<u32> sizes;

    explicit Source(const fs::path& path) {
        Reader r(path);
        require(r.word() == 1, "expected one LOD");
        r.take(4);
        require(r.word() == 1, "expected one single-material stream");
        r.take(4);
        r.take(r.word());
        require(!r.word(), "expected LOD 0");
        mesh.material_idx = r.word();
        const u32 stride = r.word(), flags = r.word();
        const u32 nv = header.vertices = r.word(), ib = r.word(), ni = r.word();
        r.take(4);
        require((flags & 15) == 3 && (stride == 20 || stride == 24) && (ib == 2 || ib == 4) &&
                nv && nv <= 10000000 && ni && ni % 3 == 0, "expected static textured mesh");
        const auto* xyz = r.take(12ull * nv);
        header.hash(xyz, 12ull * nv);
        const auto* elements = r.take(size_t(stride) * nv);
        // Simplification weights normals and locks UV seams. An attribute
        // edit can invalidate parents even if all leaf positions are fixed.
        header.hash(reinterpret_cast<const u8*>(&stride), sizeof(stride));
        header.hash(elements, size_t(stride) * nv);
        r.take(size_t(ni) * ib);
        mesh.positions.resize(nv);
        mesh.normals.resize(nv);
        auto& uvs = mesh.uv_sets.emplace_back().coords;
        uvs.resize(nv);
        for (size_t i = 0; i < nv; ++i) {
            auto& p = mesh.positions[i];
            std::memcpy(&p, xyz + 12*i, 12);
            const u8* row = elements + i * stride;
            std::memcpy(&uvs[i], row + stride - 8, 8);
            require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
                    std::isfinite(uvs[i].x) && std::isfinite(uvs[i].y), "nonfinite vertex");
            const float x = Reader::read<u16>(row + 4) * (2.f / 65535.f) - 1.f;
            const float y = Reader::read<u16>(row + 6) * (2.f / 65535.f) - 1.f;
            const float z2 = 1.f - (x*x + y*y);
            if (z2 < 0) mesh.normals[i] = {0.f, 0.f, 1.f};
            else mesh.normals[i] = {x, y, std::sqrt(z2) * ((row[3] & 2) ? 1.f : -1.f)};
        }

        require(r.word() == 0x4c48534d, "missing MSHL");
        const size_t count = header.meshlets = r.word();
        require(count && count <= ni / 3, "invalid meshlet count");
        const auto* headers = r.take(count * 60);
        const size_t vertexCount = r.word();
        const auto* vertices = r.take(vertexCount * 4);
        header.hash(vertices, vertexCount * 4);
        const size_t triangleBytes = r.word();
        const auto* triangles = r.take(triangleBytes);
        header.hash(triangles, triangleBytes);
        require(ni <= triangleBytes, "triangle data too short");
        mesh.indices.reserve(ni);
        for (size_t i = 0; i < count; ++i) {
            const u8* h = headers + 60*i;
            const size_t base = Reader::read<u32>(h), first = Reader::read<u32>(h+4);
            const size_t n = Reader::read<u32>(h+8), t = Reader::read<u32>(h+12);
            require(n && n <= 64 && t && t <= 21 && base + n <= vertexCount &&
                    first + t*3 <= triangleBytes && mesh.indices.size() + t*3 <= ni, "bad meshlet range");
            sizes.push_back(u32(t));
            for (size_t j = 0; j < t * 3; ++j) {
                const u8 local = triangles[first+j];
                require(local < n, "invalid local index");
                const u32 v = Reader::read<u32>(vertices + (base + local)*4);
                require(v < nv, "invalid position index");
                mesh.indices.push_back(v);
            }
        }
        require(mesh.indices.size() == ni, "meshlet index count mismatch");
    }
};

u32 verify(const Source& src, const ClusterDagData& dag) {
    // The BFS root must cover every emitted cluster exactly once, including
    // the simplified levels. Each group belongs to one and only one level.
    std::vector<u32> levels(dag.nodes.size()), seen(dag.clusters.size());
    require(!levels.empty(), "missing root");
    levels[0] = 1;
    for (size_t i = 0; i < levels.size(); ++i) {
        require(levels[i] != 0, "unreachable node");
        for (auto& slot : dag.nodes[i].children) {
            const u32 ref = slot.child_ref, id = ChildRefIndex(ref);
            if (IsEmptyChildRef(ref)) continue;
            if (IsLeafChildRef(ref)) {
                const u32 n = LeafChildRefCount(ref);
                require(n && id + n <= seen.size(), "invalid BVH leaf");
                for (u32 j = id; j < id + n; ++j) require(!seen[j]++, "duplicate BVH cluster");
            } else {
                require(ref == id && i < id && id < levels.size() && !levels[id], "invalid child node");
                levels[id] = levels[i] + 1;
            }
        }
    }
    std::vector<u32> offset{0};
    for (u32 n : src.sizes) offset.push_back(offset.back() + 3*n);
    std::vector<bool> anchors((src.sizes.size() + 2) / 3);
    for (size_t i = 0; i < seen.size(); ++i) {
        const auto& c = dag.clusters[i];
        require(seen[i] && c.group_id < dag.groups.size(), "unreachable cluster");
        const auto& g = dag.groups[c.group_id];
        require(g.first_cluster <= i && i - g.first_cluster < g.cluster_count, "invalid group");
        const bool leaf = c.refined_group_id == kInvalidRef;
        const size_t k = c.material_slot;
        if (leaf) {
            require(g.depth == 0 && k < src.sizes.size() && k % 3 == 0 && !anchors[k/3], "bad anchor");
            anchors[k/3] = true;
            require(c.triangle_count*3 == offset[std::min(src.sizes.size(), k + 3)] - offset[k],
                    "leaf length mismatch");
        } else {
            require(k == kInvalidRef && c.refined_group_id < c.group_id &&
                    dag.groups[c.refined_group_id].depth + 1 == g.depth, "invalid parent");
        }
        require(DecodeClusterTriBucket(c.flags) == ComputeTriBucket(c.triangle_count) &&
                c.vertex_count && c.vertex_count <= 192 && c.triangle_count && c.triangle_count <= 64 &&
                c.vertex_offset + c.vertex_count <= dag.cluster_vertices.size() &&
                c.triangle_offset + c.triangle_count*3 <= dag.cluster_triangles.size(), "bad cluster size");
        for (u32 j = 0; j < 3*c.triangle_count; ++j) {
            const u8 local = dag.cluster_triangles[c.triangle_offset + j];
            require(local < c.vertex_count, "bad cluster index");
            const u32 vid = dag.cluster_vertices[c.vertex_offset + local];
            require(vid < src.header.vertices, "bad vertex");
            if (leaf) require(vid == src.mesh.indices[offset[k] + j], "changed triangle order");
        }
    }
    require(std::all_of(anchors.begin(), anchors.end(), [](bool a) { return a; }), "missing anchor");
    // The BVH's upper error bounds must be conservative. Cross-check a
    // positive-error cut against a full scan, including simplified parents.
    const auto& g = dag.groups[dag.groups.size() - 1];
    const float eye[3] = {g.lod_center[0], g.lod_center[1],
                          g.lod_center[2] + 3.f * std::max(1.f, g.lod_radius)};
    prism::utl::vector<u32> linear, bvh;
    constexpr float threshold = 1.f / 1080.f;
    ExtractDagCutLinear(dag, eye, 1.f, .1f, threshold, linear);
    Traverse4WayBvhAdaptive(dag, eye, 1.f, .1f, threshold, 6144, bvh);
    require(!linear.empty() && linear.size() == bvh.size(), "BVH cut count mismatch");
    std::sort(bvh.begin(), bvh.end());
    require(std::equal(bvh.begin(), bvh.end(), linear.begin()), "BVH cut mismatch");
    return *std::max_element(levels.begin(), levels.end());
}

void cook(const fs::path& path, const fs::path& output, std::ostream& manifest) {
    Source src(path);
    Params params;
    params.max_vertices = 192;
    params.max_triangles = 64;
    ClusterDagData dag;
    prism::utl::vector<ErrorReport> errors;
    require(Run(src.mesh, params, dag, errors, {}, src.sizes), "cluster build failed");
    const auto height = verify(src, dag);
    auto& h = src.header;
    h.nodes = u32(dag.nodes.size());
    h.groups = u32(dag.groups.size());
    h.clusters = u32(dag.clusters.size());
    h.indices = u32(dag.cluster_vertices.size());
    h.bytes = u32(dag.cluster_triangles.size());
    h.levels = dag.max_depth;
    require(h.clusters <= h.meshlets && h.levels <= 32 && height <= 16, "exceeds player capacity");
    std::ostringstream name;
    name << std::hex << std::setfill('0') << std::setw(16) << h.fingerprint << ".pdag";
    const auto target = output / name.str();
    const auto temp = output / (name.str() + ".tmp");
    std::ofstream out(temp, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    const auto write = [&](const auto& v) {
        out.write(reinterpret_cast<const char*>(v.data()), sizeof(v[0]) * v.size());
    };
    write(dag.nodes);
    write(dag.groups);
    write(dag.clusters);
    write(dag.cluster_vertices);
    write(dag.cluster_triangles);
    out.close();
    require(bool(out), "output failed");
    fs::rename(temp, target);
    manifest << std::quoted(path.filename().string()) << ',' << name.str() << ',' << h.vertices << ','
             << src.mesh.indices.size()/3 << ',' << h.meshlets << ',' << (h.meshlets+2)/3 << ','
             << h.clusters << ',' << h.groups << ',' << h.nodes << ',' << h.levels << ',' << height << '\n';
    require(bool(manifest.flush()), "manifest failed");
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        PRIMAL_LOG_STREAM(Error, "Asset") << "Usage: StaticClusterDag OUTPUT_DIR INPUT.mesh [...]";
        return 2;
    }
    int current = 1;
    try {
        const fs::path root(argv[1]);
        fs::create_directories(root);
        std::ofstream manifest(root / "manifest.csv");
        manifest << "file,sidecar,vertices,triangles,meshlets,leaves,clusters,groups,nodes,levels,height\n";
        for (current = 2; current < argc; ++current) cook(argv[current], root, manifest);
    } catch (const std::exception& e) {
        PRIMAL_LOG_STREAM(Error, "Asset") << argv[current] << " " << e.what();
        return 1;
    }
}

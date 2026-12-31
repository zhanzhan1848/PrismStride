// Exercise the real engine reader against a source stream, independently
// of the meshoptimizer builder. Takes a directory and one or more .mesh files.
#include "Graphics/Nanite/StaticDagFile.h"
#include "Common/CoreLogStream.h"
#include "Reader.h"
#include <string_view>
using namespace prism::graphics;
using namespace prism::tools::static_dag;

static rhi::RHIMeshAsset source(const char* path) {
    rhi::RHIMeshAsset mesh{};
    Reader file(path);
    file.take(16);
    file.take(file.word());
    file.take(8);
    const auto stride = file.word();
    file.take(4);
    mesh.num_vertices = file.word();
    mesh.index_size = file.word();
    mesh.num_indices = file.word();
    file.take(4);

    const auto copy = [&](auto& dst, size_t count) {
        const auto* data = file.take(count * sizeof(dst[0]));
        dst.resize(count);
        std::memcpy(dst.data(), data, count * sizeof(dst[0]));
    };
    copy(mesh.position_buffer, 12ull * mesh.num_vertices);
    copy(mesh.element_buffer, size_t(stride) * mesh.num_vertices);
    file.take(size_t(mesh.index_size) * mesh.num_indices);
    require(file.word() == 0x4c48534d, "expected MSHL");
    const auto n = file.word();
    const auto* headers = file.take(n * 60ull);
    static_assert(offsetof(rhi::RHIMeshlet, padding) == 60);
    mesh.meshlets.resize(n);
    for (size_t i = 0; i < n; ++i)
        std::memcpy(&mesh.meshlets[i], headers + 60 * i, 60);
    copy(mesh.meshlet_vertices, file.word());
    copy(mesh.meshlet_triangles, file.word());
    return mesh;
}

static bool empty(const nanite::StaticDagFile& data) {
    return data.nodes.empty() && data.groups.empty() && data.clusters.empty() &&
           data.vertices.empty() && data.triangles.empty();
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    // A mask checks a stream of successful loads (1) and local fallbacks (0)
    // with the same loader. Without a mask all source files must load.
    const bool mixed = std::string_view(argv[2]).starts_with("--expect=");
    const auto expected = mixed ? std::string_view(argv[2]).substr(9) : std::string_view{};
    const int first = mixed ? 3 : 2;
    if (mixed && (first >= argc || expected.size() != size_t(argc - first) ||
                  expected.find_first_not_of("01") != std::string_view::npos)) return 2;

    nanite::StaticDagFile data;
    for (int i = first; i < argc; ++i) {
        auto mesh = source(argv[i]);
        const bool loaded = data.Load(argv[1], mesh);
        if (!loaded && !empty(data)) return 3;
        if (loaded != (!mixed || expected[i - first] == '1')) {
            PRIMAL_LOG_STREAM(Error, "Asset") << "Unexpected sidecar selection for " << argv[i];
            return 1;
        }
        if (!loaded) continue;
        // MSHL descriptors are not part of the fingerprint. Corrupt a
        // descriptor in memory, then ensure rejection also clears old state.
        if (!mixed) {
            mesh.meshlets[0].triangle_offset = UINT32_MAX;
            if (data.Load(argv[1], mesh) || !empty(data)) return 3;
        }
        PRIMAL_LOG_STREAM(Info, "Asset") << "Verified sidecar for " << argv[i];
    }
    return 0;
}

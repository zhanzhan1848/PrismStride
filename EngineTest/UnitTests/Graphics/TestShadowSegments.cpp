#include "Graphics/Nanite/ShadowSegments.h"
#include <algorithm>
#include <cstdio>

int main() {
    using namespace prism::graphics::nanite::shadow_segments;
    // Include the last legal ID and cut batches through the middle of meshlets.
    std::vector<std::uint32_t> ids, triangles;
    for (std::uint32_t n = 0; n <= 128; ++n) {
        const auto cluster = kClusterLimit - 129 + n;
        const auto before = ids.size();
        if (!AppendPair(0xfeed0000u + n, cluster, n, ids) || ids.size()-before != 2*((n+20)/21)) return 1;
        for (std::uint32_t tri = 0; tri < n; ++tri)
            triangles.push_back(cluster | (tri << 24));
    }
    const auto size = ids.size();
    if (AppendPair(0, kClusterLimit, 1, ids) || AppendPair(0, 12, 129, ids) || ids.size() != size) return 2;
    for (std::size_t cap : {1, 7, 13, 64, 10000}) {
        std::vector<std::uint32_t> actual;
        for (std::size_t offset = 0; offset < ids.size()/2; offset += cap) {
            for (std::size_t i = offset; i < std::min(offset+cap, ids.size()/2); ++i) {
                const auto cluster = ids[2*i+1] & 0x00ffffffu;
                const auto count = cluster - (kClusterLimit - 129);
                if (ids[2*i] != 0xfeed0000u + count) return 4;
                for (std::uint32_t v = 0; v < kVertices; v += 3) {
                    const auto tri = (v + 63 * (ids[2*i+1] >> 24)) / 3;
                    if (tri < count) actual.push_back(cluster | (tri << 24));
                }
            }
        }
        if (actual != triangles) return 3;
    }
    std::puts("All ordered shadow segments match original meshlet triangles across batch boundaries");
}

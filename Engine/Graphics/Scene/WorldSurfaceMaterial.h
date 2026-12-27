#pragma once

#include "Content/ModelSurfaceMaterial.h"
#include <bit>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace prism::graphics {

inline bool WorldTextureMasksEnabled() {
    const char* option = std::getenv("PRIMAL_WORLD_TEXTURE_MASKS");
    return option && std::strcmp(option, "1") == 0;
}

struct WorldSurfaceImage {
    uint32_t width{}, height{};
    std::vector<uint32_t> rgba;
    void Set(const unsigned char* bytes, uint32_t w, uint32_t h) {
        if (!bytes || !w || !h || uint64_t(w)*h > (128ull<<20)/sizeof(uint32_t)) {
            width = height = 0;
            rgba.clear();
            return;
        }
        width = w; height = h;
        rgba.resize(size_t(w)*h);
        std::memcpy(rgba.data(), bytes, rgba.size()*4);
    }
};

struct WorldSurfaceMaterial {
    content::ModelSurfaceMaterial values;
    WorldSurfaceImage emission;
    WorldSurfaceImage opacity;
};

// Append a sparse extension to the ordinary 12-word material records. All
// existing material IDs and all existing field offsets stay valid. UVs use
// the GPU record's tiling. RGBA8 emission is sRGB, alpha is linear.
inline bool AppendWorldSurfaceMaterials(std::span<const std::shared_ptr<const WorldSurfaceMaterial>> materials,
                                        std::vector<uint32_t>& words) {
    if (std::none_of(materials.begin(), materials.end(), [](const auto& m){ return bool(m); })) return true;
    constexpr uint64_t maxWords = (128ull << 20)/4;
    const uint32_t table = uint32_t(words.size());
    if (words.size() != materials.size()*12 || words.size() + materials.size()*12 + 4 > maxWords) return false;
    words.resize(words.size() + materials.size()*12);
    for (uint32_t i=0; i<materials.size(); ++i) {
        if (!materials[i]) continue;
        const auto& source = *materials[i];
        const auto& m = source.values;
        const uint32_t base = table + i*12;
        words[base] = 1u | (m.masked ? 2u : 0u) | (m.two_sided ? 4u : 0u);
        for (unsigned c=0; c<3; ++c)
            words[base+1+c] = std::bit_cast<uint32_t>(m.emission[c]*m.strength);
        words[base+4] = std::bit_cast<uint32_t>(m.opacity);
        words[base+5] = std::bit_cast<uint32_t>(m.cutoff);
        for (uint32_t channel=0; channel<2; ++channel) {
            const auto& image = channel ? source.opacity : source.emission;
            if (image.rgba.size() != uint64_t(image.width)*image.height ||
                words.size()+image.rgba.size()+4 > maxWords) return false;
            const uint32_t at = base+6+channel*3;
            words[at] = uint32_t(words.size());
            words[at+1] = image.width;
            words[at+2] = image.height;
            words.insert(words.end(), image.rgba.begin(), image.rgba.end());
        }
    }
    words.insert(words.end(), {0x534d4154u, 1u, uint32_t(materials.size()), table});
    return true;
}

} // namespace prism::graphics

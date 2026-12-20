#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace prism::content {

struct ModelSurfaceMaterial {
    std::array<float, 3> emission{};
    float strength{1.f};
    float opacity{1.f};
    float cutoff{.5f};
    bool masked{}, two_sided{};
    std::string emission_texture;
    std::string orm_texture;
    bool IsDefault() const {
        return emission == std::array<float,3>{} && emission_texture.empty() &&
               orm_texture.empty() && !masked && !two_sided && opacity == 1.f && strength == 1.f;
    }
};

// A length-delimited optional trailer keeps the existing geometry prefix
// readable by all model consumers. The footer is magic "SMAT", byte length.
constexpr uint32_t kModelSurfaceMagic = 0x54414d53;
constexpr uint32_t kModelSurfaceVersion = 2;
template<class Materials>
size_t ModelSurfaceTrailerSize(const Materials& materials) {
    size_t bytes = 16; // version, count, footer
    bool present = false;
    for (const auto& material : materials) {
        bytes += 36 + material.surface.emission_texture.size() + material.surface.orm_texture.size();
        present |= !material.surface.IsDefault();
    }
    return present ? bytes : 0;
}

template<class Materials, class Writer>
void WriteModelSurfaceTrailer(const Materials& materials, Writer& blob) {
    const auto bytes = ModelSurfaceTrailerSize(materials);
    if (!bytes) return;
    blob.write(kModelSurfaceVersion);
    blob.write(uint32_t(materials.size()));
    for (const auto& material : materials) {
        const auto& surface = material.surface;
        for (float v : surface.emission) blob.write(v);
        blob.write(surface.strength);
        blob.write(surface.opacity);
        blob.write(surface.cutoff);
        blob.write(uint32_t(surface.masked) | (uint32_t(surface.two_sided) << 1));
        blob.write(uint32_t(surface.emission_texture.size()));
        blob.write(surface.emission_texture.data(), surface.emission_texture.size());
        blob.write(uint32_t(surface.orm_texture.size()));
        blob.write(surface.orm_texture.data(), surface.orm_texture.size());
    }
    blob.write(kModelSurfaceMagic);
    blob.write(uint32_t(bytes));
}

inline bool ReadModelSurfaceTrailer(const void* data, size_t size, size_t expected,
                                    std::vector<ModelSurfaceMaterial>& result) {
    result.clear();
    if (size < 8) return true;
    auto* tail = static_cast<const uint8_t*>(data) + size - 8;
    uint32_t footer[2]{};
    std::memcpy(footer, tail, sizeof(footer));
    if (footer[0] != kModelSurfaceMagic) return true;
    if (footer[1] > size || footer[1] < 16) return false;
    const uint8_t* p = tail + 8 - footer[1];
    uint32_t hdr[2]{};
    std::memcpy(hdr, p, sizeof(hdr));
    p += sizeof(hdr);
    const uint32_t version = hdr[0];
    if ((version != 1 && version != kModelSurfaceVersion) ||
        hdr[1] != expected || hdr[1] > size_t(tail - p)/32) return false;
    std::vector<ModelSurfaceMaterial> records(expected);
    for (auto& s : records) {
        if (tail - p < 32) return false;
        float values[6]{};
        uint32_t flags{}, length{};
        std::memcpy(values, p, 24);
        std::memcpy(&flags, p + 24, 4);
        std::memcpy(&length, p + 28, 4);
        p += 32;
        if (flags > 3 || length > size_t(tail - p) ||
            !std::all_of(std::begin(values), std::end(values), [](float x){ return std::isfinite(x) && x >= 0.f; }) ||
            values[4] > 1.f || values[5] > 1.f) return false;
        std::copy_n(values, 3, s.emission.begin());
        s.strength = values[3];
        s.opacity = values[4];
        s.cutoff = values[5];
        s.masked = (flags & 1) != 0;
        s.two_sided = (flags & 2) != 0;
        s.emission_texture.assign(reinterpret_cast<const char*>(p), length);
        p += length;
        if (version >= 2) {
            if (tail - p < 4) return false;
            uint32_t orm_length{};
            std::memcpy(&orm_length, p, 4);
            p += 4;
            if (orm_length > size_t(tail - p)) return false;
            s.orm_texture.assign(reinterpret_cast<const char*>(p), orm_length);
            p += orm_length;
        }
    }
    if (p != tail) return false;
    result = std::move(records);
    return true;
}

} // namespace prism::content

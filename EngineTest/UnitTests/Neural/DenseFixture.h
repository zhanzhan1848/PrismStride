#pragma once

#include "Core/PnnModel.h"

#include <array>
#include <bit>

namespace prism::neural::test {

// A one-layer v2 dense model with identity encoding: [x+2y, x-y, 1-x].
inline std::vector<u8> AffineFixture() {
    constexpr auto bits = [](float value) { return std::bit_cast<u32>(value); };
    constexpr std::array<u32, 23> words{
        kPnnMagic, 2, 1, 0, 2, 3, 0, 0,
        0, 2, 3, 0, 0, 0,
        bits(1), bits(2), bits(1), bits(-1), bits(-1), bits(0),
        bits(0), bits(0), bits(1)
    };
    std::vector<u8> bytes;
    bytes.reserve(words.size() * sizeof(u32));
    for (const u32 word : words) {
        for (unsigned shift = 0; shift < 32; shift += 8) {
            bytes.push_back(static_cast<u8>(word >> shift));
        }
    }
    return bytes;
}

} // namespace prism::neural::test

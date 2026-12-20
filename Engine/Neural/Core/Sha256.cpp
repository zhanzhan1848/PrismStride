#include "Sha256.h"

#include <algorithm>
#include <array>
#include <bit>

namespace prism::neural {
namespace {

constexpr std::array<std::uint32_t, 64> roundConstants{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

void Compress(std::span<const std::uint8_t, 64> block, std::array<std::uint32_t, 8>& state) {
    std::array<std::uint32_t, 64> schedule{};
    for (std::size_t i = 0; i < 16; ++i) {
        for (auto byte : block.subspan(4 * i, 4)) schedule[i] = (schedule[i] << 8) | byte;
    }
    for (std::size_t i = 16; i < schedule.size(); ++i) {
        const auto x = schedule[i - 15];
        const auto y = schedule[i - 2];
        const auto low = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
        const auto high = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
        schedule[i] = schedule[i - 16] + low + schedule[i - 7] + high;
    }
    auto [a, b, c, d, e, f, g, h] = state;
    for (std::size_t i = 0; i < schedule.size(); ++i) {
        const auto high = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const auto choose = (e & f) ^ (~e & g);
        const auto first = h + high + choose + roundConstants[i] + schedule[i];
        const auto low = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const auto majority = (a & b) ^ (a & c) ^ (b & c);
        h = g;
        g = f;
        f = e;
        e = d + first;
        d = c;
        c = b;
        b = a;
        a = first + low + majority;
    }
    const std::array words{a, b, c, d, e, f, g, h};
    for (std::size_t i = 0; i < state.size(); ++i) state[i] += words[i];
}

} // namespace

std::string Sha256(std::span<const std::uint8_t> bytes) {
    std::array<std::uint32_t, 8> state{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const std::uint64_t lengthBits = static_cast<std::uint64_t>(bytes.size()) * 8;
    while (bytes.size() >= 64) {
        Compress(bytes.first<64>(), state);
        bytes = bytes.subspan(64);
    }
    std::array<std::uint8_t, 128> pad{};
    std::copy(bytes.begin(), bytes.end(), pad.begin());
    pad[bytes.size()] = 0x80;
    const std::size_t paddingSize = bytes.size() < 56 ? 64 : 128;
    for (unsigned i = 0; i < 8; ++i) pad[paddingSize - 1 - i] = static_cast<std::uint8_t>(lengthBits >> (8 * i));
    const auto padded = std::span<const std::uint8_t, 128>(pad);
    Compress(padded.first<64>(), state);
    if (paddingSize == 128) Compress(padded.last<64>(), state);

    constexpr char hex[] = "0123456789abcdef";
    std::string digest;
    digest.reserve(64);
    for (auto word : state) {
        for (int nibble = 7; nibble >= 0; --nibble) digest.push_back(hex[(word >> (4 * nibble)) & 15]);
    }
    return digest;
}

} // namespace prism::neural

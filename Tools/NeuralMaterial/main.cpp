#include "Backends/CPU/Backend.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace {

using namespace prism::neural;
constexpr u32 kMagic = 0x544d4e50;
constexpr u32 kBlock = 4;
constexpr u32 kLatents = 8;
constexpr u32 kPixelsPerBlock = kBlock * kBlock;
constexpr u32 kRgb = 3;

u32 Word(std::span<const u8> bytes, std::size_t offset) {
    u32 value = 0;
    for (std::size_t i = 0; i < sizeof(u32); ++i) value |= u32(bytes[offset + i]) << (8 * i);
    return value;
}

Status Decode(std::span<const u8> file, std::vector<u8>& tga) {
    constexpr std::size_t header = 7 * sizeof(u32);
    if (file.size() < header || Word(file, 0) != kMagic || Word(file, 4) != 1 ||
        Word(file, 16) != kBlock || Word(file, 20) != kLatents) {
        return {Error::InvalidModel, "expected an RGB neural material v1 payload"};
    }
    const u32 w = Word(file, 8), h = Word(file, 12);
    if (w == 0 || h == 0 || w > 8192 || h > 8192) {
        return {Error::OutOfRange, "texture width or height is outside 1–8192 pixels"};
    }
    const u32 modelBytes = Word(file, 24);
    const u32 blockColumns = (w + kBlock - 1) / kBlock;
    const u32 blockRows = (h + kBlock - 1) / kBlock;
    const std::size_t count = static_cast<std::size_t>(blockColumns) * blockRows;
    if (modelBytes > file.size() - header || file.size() - header - modelBytes != count * kLatents) {
        return {Error::InvalidModel, "neural material payload size does not match its declared dimensions"};
    }
    const ModelSignature signature{{"blocks", "material.basecolor.block.i8.v1", kLatents},
                                   {"rgb", "material.basecolor.rgb8.v1", kPixelsPerBlock * kRgb}};
    std::shared_ptr<const DenseModel> model;
    if (auto status = DenseModel::Load(file.subspan(header, modelBytes),
            {"offline-material", "basecolor-block-decoder", 1}, signature, model); !status) return status;
    Session session("offline-material");
    if (auto status = session.Prepare(model, kCpuDenseBackend); !status) return status;

    constexpr std::size_t tgaHeader = 18;
    tga.resize(tgaHeader + static_cast<std::size_t>(w) * h * kRgb);
    tga[2] = 2; // uncompressed true color
    tga[12] = static_cast<u8>(w);
    tga[13] = static_cast<u8>(w >> 8);
    tga[14] = static_cast<u8>(h);
    tga[15] = static_cast<u8>(h >> 8);
    tga[16] = 24;
    tga[17] = 0x20; // top-left origin
    const auto codes = file.subspan(header + modelBytes);
    const auto& input = signature.input;
    const auto& output = signature.output;
    std::vector<float> features, pixels;
    for (std::size_t first = 0; first < count; first += signature.maxBatch) {
        const std::size_t batch = std::min(signature.maxBatch, count - first);
        features.resize(batch * input.width);
        pixels.resize(batch * output.width);
        for (std::size_t i = 0; i < features.size(); ++i) {
            features[i] = static_cast<float>(std::bit_cast<std::int8_t>(codes[first * kLatents + i]));
        }
        if (const auto status = session.Run(
                {features, input.name, input.schema, batch, input.width, input.width * sizeof(float)},
                {pixels, output.name, output.schema, batch, output.width, output.width * sizeof(float)});
            !status) return status;

        for (std::size_t row = 0; row < batch; ++row) {
            const u32 baseX = static_cast<u32>((first + row) % blockColumns) * kBlock;
            const u32 baseY = static_cast<u32>((first + row) / blockColumns) * kBlock;
            for (u32 y = 0; y < kBlock && baseY + y < h; ++y) {
                for (u32 x = 0; x < kBlock && baseX + x < w; ++x) {
                    const auto src = row * output.width + (y * kBlock + x) * kRgb;
                    const auto dest = tgaHeader + (static_cast<std::size_t>(baseY + y) * w + baseX + x) * kRgb;
                    for (u32 c = 0; c < kRgb; ++c) {
                        tga[dest + c] = static_cast<u8>(std::lround(std::clamp(pixels[src + 2 - c], 0.f, 255.f)));
                    }
                }
            }
        }
    }
    return {};
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4 || std::string_view(argv[1]) != "decode") {
        std::cerr << "Usage: neural-material decode <material.pnmt> <basecolor.tga>\n";
        return 2;
    }
    std::ifstream file(std::filesystem::path(argv[2]), std::ios::binary);
    if (!file) {
        std::cerr << "Cannot open material payload\n";
        return 2;
    }
    const std::vector<u8> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    const auto start = std::chrono::steady_clock::now();
    std::vector<u8> image;
    const auto status = Decode(bytes, image);
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    if (!status) {
        std::cerr << status.reason << '\n';
        return 1;
    }
    std::ofstream out(std::filesystem::path(argv[3]), std::ios::binary);
    if (!out.write(reinterpret_cast<const char*>(image.data()), static_cast<std::streamsize>(image.size()))) {
        std::cerr << "Cannot write decoded material texture\n";
        return 2;
    }
    std::cout << "compressed_bytes=" << bytes.size() << " rgb_bytes=" << image.size() - 18
              << " decode_ms=" << elapsed << '\n';
    return 0;
}

/**
 * @file TestNeuralWeights.cpp
 * @brief .pnn 解析 + CPU 参考前向的单测（无 GPU 依赖）
 *
 * 覆盖三块：
 *   1. 合成网络（1 级 hash grid + 2 层 MLP）解析与手算前向对拍；
 *   2. 失败路径（坏 magic / 截断 / 坏版本 / 层链断裂）必须拒绝；
 *   3. Python 训练器导出的 parity 向量（EngineTest/assets/Neural/
 *      test_parity.bin）：编码级 atol 1e-6，端到端 atol 2e-4（累加顺序差异）。
 *      使用显式的样本目录，缺失或不完整的对照样本视为失败。
 */
#include "Engine/Graphics/Neural/NeuralWeights.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace prism::graphics::neural;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")"   \
                      << std::endl;                                         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

template <typename T>
void Append(std::vector<std::uint8_t>& blob, const T& v) {
    const size_t off = blob.size();
    blob.resize(off + sizeof(T));
    std::memcpy(blob.data() + off, &v, sizeof(T));
}

// 合成网络：levels=1, F=2, entries=4 → in_dim=4；4→3 relu；3→2 sigmoid。
std::vector<std::uint8_t> BuildSyntheticPnn() {
    std::vector<std::uint8_t> blob;
    Append(blob, kPnnMagic);
    Append(blob, kPnnVersion);
    Append(blob, std::uint32_t{2});       // layer_count
    Append(blob, std::uint32_t{8});       // table_element_count (1*4*2)
    Append(blob, std::uint32_t{4});       // input_dim
    Append(blob, std::uint32_t{2});       // output_dim
    Append(blob, std::uint32_t{1});       // param_count
    Append(blob, std::uint32_t{0});       // reserved
    Append(blob, std::uint32_t{2});       // level_res[0] = 2
    // layer 0: 4→3 relu
    Append(blob, std::uint32_t{4});
    Append(blob, std::uint32_t{3});
    blob.push_back(1);  // relu
    blob.push_back(0);  // f32
    Append(blob, std::uint16_t{0});
    // layer 1: 3→2 sigmoid
    Append(blob, std::uint32_t{3});
    Append(blob, std::uint32_t{2});
    blob.push_back(2);  // sigmoid
    blob.push_back(0);
    Append(blob, std::uint16_t{0});
    // table: 8 f32（0.0,0.1,...,0.7）
    for (int i = 0; i < 8; ++i) Append(blob, 0.1f * i);
    // W0 (3x4 row-major) + b0
    for (int o = 0; o < 3; ++o)
        for (int i = 0; i < 4; ++i) Append(blob, 0.25f * (o + 1) - 0.1f * i);
    Append(blob, 0.5f); Append(blob, -0.25f); Append(blob, 0.125f);
    // W1 (2x3) + b1
    Append(blob, 0.75f); Append(blob, -0.5f); Append(blob, 0.25f);
    Append(blob, 0.5f); Append(blob, 0.125f); Append(blob, -0.375f);
    Append(blob, 0.1f); Append(blob, -0.2f);
    return blob;
}

bool NearlyEqual(float a, float b, float atol) {
    return std::fabs(a - b) <= atol;
}

void TestSynthetic() {
    const std::vector<std::uint8_t> blob = BuildSyntheticPnn();
    NeuralNetwork net;
    std::string err;
    CHECK(ParsePnn(blob.data(), blob.size(), net, &err), "synthetic parse failed: " + err);
    if (g_failures) return;
    CHECK(net.input_dim == 4 && net.output_dim == 2, "synthetic dims");
    CHECK(net.layers.size() == 2, "synthetic layer count");
    CHECK(net.level_res.size() == 1 && net.level_res[0] == 2, "synthetic level_res");
    CHECK(net.table.size() == 8, "synthetic table size");

    // 手算：uv = (0.25, 0.75)，res=2 → qx=0.5, qy=1.5
    // level0: flx=0, fly=1, i0=0, j0=1, fx=0.5, fy=0.5, i1=1, j1=1（clamp 1）
    // corners hash(l=0): h = 0 ^ i*P_I ^ j*P_J; h *= MIX; h ^= h>>15; mask 3
    auto hash3 = [](std::uint32_t i, std::uint32_t j) {
        std::uint32_t h = i * 0x85EBCA6Bu;
        h ^= j * 0xC2B2AE35u;
        h *= 0x27D4EB2Fu;
        h ^= h >> 15u;
        return h & 3u;
    };
    const std::uint32_t idx[2][2] = {
        {hash3(0, 1), hash3(0, 1)},  // (i0,j0) (i0,j1)
        {hash3(1, 1), hash3(1, 1)},  // (i1,j0) (i1,j1)
    };
    (void)idx;

    std::vector<float> feat(4);
    CHECK(HashEncode(net, 0.25f, 0.75f, feat.data()), "synthetic hash encode");
    // 手算插值（w = 0.5/0.5）：c0 = (f00+f10+f01+f11)*0.25 per comp
    const auto at = [&](std::uint32_t i, std::uint32_t j, int c) {
        return net.table[(hash3(i, j) * 2 + c)];
    };
    const float c0 = 0.25f * (at(0, 1, 0) + at(1, 1, 0) + at(0, 1, 0) + at(1, 1, 0));
    const float c1 = 0.25f * (at(0, 1, 1) + at(1, 1, 1) + at(0, 1, 1) + at(1, 1, 1));
    CHECK(NearlyEqual(feat[0], c0, 1e-6f), "synthetic feat[0]");
    CHECK(NearlyEqual(feat[1], c1, 1e-6f), "synthetic feat[1]");
    CHECK(NearlyEqual(feat[2], 0.25f, 1e-7f) && NearlyEqual(feat[3], 0.75f, 1e-7f),
          "synthetic raw uv append");

    // 端到端手算
    std::vector<float> scratch, out(2);
    CHECK(ReferenceForward(net, feat.data() + 2, out.data(), scratch), "synthetic forward");
    // hidden: h[o] = relu(b0[o] + Σ feat[i]*W0[o][i])
    float h[3];
    const float* w0 = net.weights.data();
    for (int o = 0; o < 3; ++o) {
        float acc = net.weights[12 + o];   // b0 after 12 W0 floats
        for (int i = 0; i < 4; ++i) acc += feat[i] * w0[o * 4 + i];
        h[o] = acc > 0 ? acc : 0;
    }
    const float* w1 = net.weights.data() + 15;   // W1 after W0(12)+b0(3)
    for (int o = 0; o < 2; ++o) {
        float acc = net.weights[15 + 6 + o];     // b1 after W1(6)
        for (int i = 0; i < 3; ++i) acc += h[i] * w1[o * 3 + i];
        const float expect = 1.0f / (1.0f + std::exp(-acc));
        CHECK(NearlyEqual(out[o], expect, 1e-6f), "synthetic mlp out");
    }
}

void TestRejects() {
    NeuralNetwork net;
    std::string err;
    const std::vector<std::uint8_t> good = BuildSyntheticPnn();

    auto bad = good;
    bad[0] = 0xFF;
    CHECK(!ParsePnn(bad.data(), bad.size(), net, &err), "bad magic must fail");

    CHECK(!ParsePnn(good.data(), 16, net, &err), "truncated header must fail");

    auto badver = good;
    badver[4] = 9;
    CHECK(!ParsePnn(badver.data(), badver.size(), net, &err), "bad version must fail");

    // 层链断裂：layer1.in_dim 改成 5。
    auto broken = good;
    const size_t l1_in_off = kPnnHeaderSize + 4 + 12; // header, one resolution, first v1 layer
    broken[l1_in_off] = 5;
    CHECK(!ParsePnn(broken.data(), broken.size(), net, &err), "broken chain must fail");
    CHECK(err == "pnn: layer chain broken", "broken chain diagnostic");

    // 截断 payload。
    CHECK(!ParsePnn(good.data(), good.size() - 8, net, &err), "truncated payload must fail");
}

void TestConvZeroPadding() {
    NeuralNetwork net;
    net.input_dim = net.output_dim = 1;
    net.layers = {{.in_dim = 1, .out_dim = 1, .kind = LayerKind::Conv,
                   .kernel = 3, .stride = 1, .pad = 1, .b_offset = 9}};
    net.weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 0.0f};
    constexpr int width = 5;
    constexpr int height = 3;
    std::array<float, width * height> input{}, output{}, expected{};
    std::vector<float> scratch;
    for (int corner : {0, width - 1, width * (height - 1), width * height - 1}) {
        input.fill(0);
        expected.fill(0);
        input[corner] = 1;
        for (int k = 0; k < 9; ++k) {
            const int y = corner / width + 1 - k / 3;
            const int x = corner % width + 1 - k % 3;
            if (0 <= y && y < height && 0 <= x && x < width) {
                expected[y * width + x] = static_cast<float>(k + 1);
            }
        }
        CHECK(ReferenceForwardConv(net, input.data(), width, height, output.data(), scratch),
              "corner impulse forward");
        CHECK(output == expected, "corner impulse against independent zero-padding reference");
    }
    input.fill(1);
    expected = {28, 39, 39, 39, 24, 33, 45, 45, 45, 27, 16, 21, 21, 21, 12};
    CHECK(ReferenceForwardConv(net, input.data(), width, height, output.data(), scratch),
          "constant field forward");
    CHECK(output == expected, "constant field against zero-padding sums");
}

bool ReadFixture(const std::filesystem::path& path, std::vector<std::uint8_t>& bytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0) {
        CHECK(false, "missing or empty fixture " + path.filename().string());
        return false;
    }
    bytes.resize(static_cast<std::size_t>(size));
    file.seekg(0);
    const bool read = static_cast<bool>(
        file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)));
    CHECK(read, "reading fixture " + path.filename().string());
    return read;
}

void TestParityVectors(const std::filesystem::path& fixtures) {
    std::vector<std::uint8_t> bytes;
    if (!ReadFixture(fixtures / "test_parity.bin", bytes)) return;
    constexpr std::size_t header_bytes = 5 * sizeof(std::uint32_t);
    CHECK(bytes.size() >= header_bytes, "MLP parity header");
    if (bytes.size() < header_bytes) return;
    constexpr std::uint32_t kParityMagic = 0x56504E50;  // "PNPV"
    size_t pos = 0;
    auto rd32 = [&]() {
        std::uint32_t v;
        std::memcpy(&v, bytes.data() + pos, 4);
        pos += 4;
        return v;
    };
    auto rdf32 = [&]() {
        float v;
        std::memcpy(&v, bytes.data() + pos, 4);
        pos += 4;
        return v;
    };
    const bool valid_magic = rd32() == kParityMagic;
    const bool valid_version = rd32() == 1;
    CHECK(valid_magic && valid_version, "MLP parity magic and version");
    if (!valid_magic || !valid_version) return;
    const std::uint32_t n = rd32();
    const std::uint32_t in_dim = rd32();
    const std::uint32_t out_dim = rd32();
    NeuralNetwork net;
    std::string err;
    const auto model = (fixtures / "test_image.pnn").string();
    const bool loaded = LoadPnnFile(model.c_str(), net, &err);
    CHECK(loaded, "loading test_image.pnn: " + err);
    if (!loaded) return;
    const bool valid_shape = n == 64 && net.input_dim == in_dim && net.output_dim == out_dim;
    CHECK(valid_shape, "MLP parity sample count and dimensions");
    if (!valid_shape) return;
    const std::size_t expected_bytes =
        header_bytes + n * (std::size_t{2} + in_dim + out_dim) * sizeof(float);
    CHECK(bytes.size() == expected_bytes, "MLP parity payload size");
    if (bytes.size() != expected_bytes) return;

    std::vector<float> uv(n * 2), enc(n * in_dim), expect(n * out_dim);
    for (std::uint32_t i = 0; i < n * 2; ++i) uv[i] = rdf32();
    for (std::uint32_t i = 0; i < n * in_dim; ++i) enc[i] = rdf32();
    for (std::uint32_t i = 0; i < n * out_dim; ++i) expect[i] = rdf32();

    std::uint32_t enc_bad = 0, fwd_bad = 0;
    std::vector<float> feat(in_dim), scratch, out(out_dim);
    float enc_max_err = 0.0f, fwd_max_err = 0.0f;
    for (std::uint32_t p = 0; p < n; ++p) {
        if (!HashEncode(net, uv[p * 2], uv[p * 2 + 1], feat.data())) {
            CHECK(false, "MLP parity encoding");
            return;
        }
        for (std::uint32_t i = 0; i < in_dim; ++i) {
            const float e = std::fabs(feat[i] - enc[p * in_dim + i]);
            enc_max_err = std::max(enc_max_err, e);
            if (!std::isfinite(e) || e > 1e-6f) ++enc_bad;
        }
        const float uv2[2] = {uv[p * 2], uv[p * 2 + 1]};
        if (!ReferenceForward(net, uv2, out.data(), scratch)) {
            CHECK(false, "MLP parity forward");
            return;
        }
        for (std::uint32_t i = 0; i < out_dim; ++i) {
            const float e = std::fabs(out[i] - expect[p * out_dim + i]);
            fwd_max_err = std::max(e, fwd_max_err);
            if (!std::isfinite(e) || e > 2e-4f) ++fwd_bad;
        }
    }
    std::cout << "[parity] n=" << n << " enc_max_err=" << enc_max_err
              << " fwd_max_err=" << fwd_max_err << std::endl;
    CHECK(enc_bad == 0, "hash-encoding parity (atol 1e-6)");
    CHECK(fwd_bad == 0, "end-to-end forward parity (atol 2e-4)");
}

void TestConvParityVectors(const std::filesystem::path& fixtures) {
    // denoiser.pnn（v2 conv）+ denoiser_parity.bin：torch 全前向期望，
    // 保留历史内部像素指标，独立的已知核覆盖边缘和角点。
    NeuralNetwork net;
    std::string err;
    const auto model = (fixtures / "denoiser.pnn").string();
    const bool loaded = LoadPnnFile(model.c_str(), net, &err);
    CHECK(loaded, "loading denoiser.pnn: " + err);
    if (!loaded) return;
    CHECK(net.version == 2 && net.layers.size() == 4, "denoiser net shape");
    CHECK(net.input_dim == 7 && net.output_dim == 3, "denoiser dims");

    std::vector<std::uint8_t> bytes;
    if (!ReadFixture(fixtures / "denoiser_parity.bin", bytes)) return;
    constexpr std::size_t header_bytes = 5 * sizeof(std::uint32_t);
    CHECK(bytes.size() >= header_bytes, "conv parity header");
    if (bytes.size() < header_bytes) return;
    size_t pos = 0;
    auto rd32 = [&]() {
        std::uint32_t v;
        std::memcpy(&v, bytes.data() + pos, 4);
        pos += 4;
        return v;
    };
    const bool valid_magic = rd32() == 0x32504E50;   // "PNP2"
    CHECK(valid_magic, "conv parity magic");
    if (!valid_magic) return;
    const std::uint32_t ph = rd32(), pw = rd32(), cin = rd32(), cout = rd32();
    const bool valid_shape =
        ph == 16 && pw == 16 && cin == 7 && cout == 3 &&
        cin == net.input_dim && cout == net.output_dim;
    CHECK(valid_shape, "conv parity dims");
    if (!valid_shape) return;
    const std::size_t expected_bytes = header_bytes + ph * pw * (cin + cout) * sizeof(float);
    CHECK(bytes.size() == expected_bytes, "conv parity payload size");
    if (bytes.size() != expected_bytes) return;
    std::vector<float> in(ph * pw * cin), expect(ph * pw * cout);
    std::memcpy(in.data(), bytes.data() + pos, in.size() * 4);
    pos += in.size() * 4;
    std::memcpy(expect.data(), bytes.data() + pos, expect.size() * 4);

    std::vector<float> scratch, out((size_t)cout * ph * pw);
    const bool executed = ReferenceForwardConv(net, in.data(), pw, ph, out.data(), scratch);
    CHECK(executed, "conv forward runs");
    if (!executed) return;
    float max_err = 0.0f;
    std::size_t nonfinite = 0;
    for (std::uint32_t y = 1; y < ph - 1; ++y) {
        for (std::uint32_t x = 1; x < pw - 1; ++x) {
            for (std::uint32_t c = 0; c < cout; ++c) {
                const float got = out[(size_t)c * ph * pw + y * pw + x];
                const float exp = expect[(size_t)c * ph * pw + y * pw + x];
                const float error = std::fabs(got - exp);
                if (std::isfinite(error)) max_err = std::max(max_err, error);
                else ++nonfinite;
            }
        }
    }
    std::cout << "[conv parity] elements=" << (pw - 2) * (ph - 2) * cout
              << " interior max_err=" << max_err << std::endl;
    CHECK(nonfinite == 0, "conv parity finite values");
    CHECK(max_err < 2e-4f, "conv parity (atol 2e-4, interior)");
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path fixtures = argc == 2 ? argv[1] : "EngineTest/assets/Neural";
    std::cout << "== TestNeuralWeights ==" << std::endl;
    TestSynthetic();
    TestRejects();
    TestConvZeroPadding();
    TestParityVectors(fixtures);
    TestConvParityVectors(fixtures);
    if (g_failures) {
        std::cerr << "FAILED: " << g_failures << " check(s)" << std::endl;
        return 1;
    }
    std::cout << "PASSED" << std::endl;
    return 0;
}

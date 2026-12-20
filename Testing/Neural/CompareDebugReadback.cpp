#include "Backends/CPU/Reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>

namespace {

float FromHalf(std::uint16_t half) {
    const auto exponent = (half >> 10) & 31;
    const auto mantissa = half & 1023;
    if (exponent == 31) return std::numeric_limits<float>::quiet_NaN();
    const auto value = exponent == 0 ? std::ldexp(float(mantissa), -24)
                                     : std::ldexp(float(1024 + mantissa), exponent - 25);
    return (half & 0x8000) ? -value : value;
}

float Smooth(float lo, float hi, float v) {
    const float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

std::array<float, 3> GroundTruth(float u, float v) {
    const std::array skyLow{0.06f, 0.12f, 0.38f}, skyHigh{1.f, 0.50f, 0.18f};
    const std::array mountainLow{0.05f, 0.07f, 0.10f}, mountainHigh{0.16f, 0.13f, 0.17f};
    const float sun = 1.6f * std::exp(-14.f * std::hypot(u - 0.62f, v - 0.40f));
    const float ridgeHeight = 0.30f + 0.08f * std::sin(u * 9.f) + 0.05f * std::sin(u * 23.f + 1.7f)
                                    + 0.02f * std::sin(u * 57.f + 0.5f);
    const float ridge = 1.f - Smooth(ridgeHeight - 0.004f, ridgeHeight + 0.004f, v);
    std::array<float, 3> result{};
    for (std::size_t c = 0; c < 3; ++c) {
        const float sky = std::lerp(skyLow[c], skyHigh[c], Smooth(0.12f, 0.88f, v));
        const float mountain = std::lerp(mountainLow[c], mountainHigh[c], Smooth(0.f, 0.25f, v));
        result[c] = std::clamp(std::lerp(sky + sun, mountain + 0.25f * sun, ridge), 0.f, 1.f);
    }
    return result;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: CompareDebugReadback <v1.pnn> <dump.raw> <width> <height>\n";
        return 2;
    }
    prism::neural::NeuralNetwork model;
    std::string error;
    if (!prism::neural::LoadPnnFile(argv[1], model, &error) || model.output_dim != 3) {
        std::cerr << "Expected a trained RGB model: " << error << '\n';
        return 2;
    }
    const int width = std::stoi(argv[3]);
    const int height = std::stoi(argv[4]);
    if (width < 32 || height < 16) return 2;
    std::ifstream capture(argv[2], std::ios::binary | std::ios::ate);
    if (capture.tellg() != 8LL * width * height) {
        std::cerr << "Expected a complete RGBA16F readback\n";
        return 2;
    }
    std::vector<float> scratch;
    float reconstructionError = 0, referenceError = 0;
    for (int j = 0; j <= 8; ++j) {
        for (int i = 0; i <= 16; ++i) {
            const int x = i * (width - 1) / 16;
            const int y = j * (height - 1) / 8;
            const std::array uv{(x + 0.5f) / width, (y + 0.5f) / height};
            std::array<float, 3> expected{};
            const bool modelHalf = x < width / 2;
            if (modelHalf) {
                if (!prism::neural::ReferenceForward(model, uv.data(), expected.data(), scratch)) return 1;
            } else {
                expected = GroundTruth(uv[0], uv[1]);
            }
            std::array<std::uint16_t, 4> rgba{};
            capture.seekg(8LL * (y * width + x));
            if (!capture.read(reinterpret_cast<char*>(rgba.data()), sizeof(rgba))) return 2;
            auto& worst = modelHalf ? reconstructionError : referenceError;
            for (std::size_t c = 0; c < 3; ++c) {
                const float errorValue = std::abs(FromHalf(rgba[c]) - expected[c]);
                if (!std::isfinite(errorValue)) return 1;
                worst = std::max(worst, errorValue);
            }
        }
    }
    std::cout << "Debug RGBA16F 153 points: model max=" << reconstructionError
              << " reference max=" << referenceError << '\n';
    return reconstructionError <= 0.003f && referenceError <= 0.003f ? 0 : 1;
}

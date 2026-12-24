#pragma once

#include <cmath>
#include <cstdint>

namespace ssao_baseline {

// Positive R16F has monotone bit ordering. Reject invalid encodings before
// doing float math (including under -ffast-math). The shader floor rounds to 0x2e66.
inline double Value(std::uint16_t h) {
    return std::ldexp(1.0 + (h & 1023) / 1024.0, int(h >> 10) - 15);
}

struct Signal {
    std::uint64_t hash{14695981039346656037ULL};
    std::uint32_t darker{};
    double center{}, minimum{1};
};

inline bool Measure(const std::uint16_t* data, unsigned side, bool cavity, Signal& out) {
    if (!data || side < 64) return false;
    out = {};
    unsigned samples = 0;
    for (unsigned y = 0; y < side; ++y) {
        for (unsigned x = 0; x < side; ++x) {
            const auto raw = data[y * side + x];
            if (raw < 0x2e65 || raw > 0x3c00 || (y < side / 8 && raw != 0x3c00)) return false;
            out.hash = (out.hash ^ (raw & 255)) * 1099511628211ULL;
            out.hash = (out.hash ^ (raw >> 8)) * 1099511628211ULL;
            const double value = Value(raw);
            if (value < out.minimum) out.minimum = value;
            if (value < 0.99) ++out.darker;
            if (x > side / 2 - side / 32 && x < side / 2 + side / 32 &&
                y > side / 2 - side / 32 && y < side / 2 + side / 32) {
                out.center += value;
                ++samples;
            }
        }
    }
    out.center /= samples;
    return cavity ? (out.darker > 0 && out.center < 0.98) : out.center > 0.995;
}

// At this interior pixel the 5x5 kernel has constant depth and normal. Their
// bilateral factors cancel, leaving the spatial Gaussian and bilinear trace.
inline double FilterCenter(const std::uint16_t* trace, unsigned side) {
    double sum = 0, weights = 0;
    const int half = int(side / 2);
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            const double tx = (half + x) * 0.5 - 0.25, ty = (half + y) * 0.5 - 0.25;
            const int i = int(ty) * half + int(tx);
            const double u = tx - int(tx), v = ty - int(ty);
            const double a = Value(trace[i]) * (1-u) + Value(trace[i+1]) * u;
            const double b = Value(trace[i+half]) * (1-u) + Value(trace[i+half+1]) * u;
            const double w = std::exp(-(x*x + y*y) / 8.0);
            sum += (a * (1-v) + b * v) * w;
            weights += w;
        }
    }
    return sum / weights;
}

} // namespace ssao_baseline

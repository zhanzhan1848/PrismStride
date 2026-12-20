#include "Reference.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace prism::neural {
namespace {

// PRIMAL NEURAL SPEC v1 — hash 常量（勿改，四处同步）。
constexpr u32 kHashSalt = 0x9E3779B9u;
constexpr u32 kHashPrimeI = 0x85EBCA6Bu;
constexpr u32 kHashPrimeJ = 0xC2B2AE35u;
constexpr u32 kHashMix = 0x27D4EB2Fu;

constexpr u32 kEncodingFeatures = 2;

u32 Hash3(u32 i, u32 j, u32 l) {
    u32 h = l * kHashSalt;
    h ^= i * kHashPrimeI;
    h ^= j * kHashPrimeJ;
    h *= kHashMix;
    h ^= h >> 15;
    return h;
}

f32 ApplyActivation(Activation act, f32 x) {
    switch (act) {
    case Activation::Relu: return x > 0.0f ? x : 0.0f;
    case Activation::Sigmoid: return 1.0f / (1.0f + std::exp(-x));
    case Activation::Tanh: return std::tanh(x);
    case Activation::None:
    default: return x;
    }
}

std::size_t DenseScratchWidth(const NeuralNetwork& net) {
    std::size_t width = net.input_dim;
    for (const LayerDesc& layer : net.layers) {
        width = std::max<std::size_t>(width, layer.out_dim);
    }
    return width;
}

void EvaluateDense(const NeuralNetwork& net, f32* src, f32* dst, f32* out) {
    for (const LayerDesc& d : net.layers) {
        const f32* w = net.weights.data() + d.w_offset;
        const f32* b = net.weights.data() + d.b_offset;
        for (u32 o = 0; o < d.out_dim; ++o) {
            const f32* row = w + (size_t)o * d.in_dim;
            f32 acc = b[o];
            for (u32 i = 0; i < d.in_dim; ++i) acc += src[i] * row[i];
            dst[o] = ApplyActivation(d.activation, acc);
        }
        std::swap(src, dst);
    }
    std::copy_n(src, net.output_dim, out);
}

} // namespace

bool HashEncode(const NeuralNetwork& net, f32 u, f32 v, f32* feat) {
    if (!feat || !std::isfinite(u) || !std::isfinite(v) || u < 0 || u > 1 || v < 0 || v > 1) {
        return false;
    }
    const u32 levels = (u32)net.level_res.size();
    if (levels == 0 || net.table.empty()) return false;
    if (net.input_dim != levels * kEncodingFeatures + 2) return false;

    for (u32 l = 0; l < levels; ++l) {
        const f32 res = (f32)net.level_res[l];
        const f32 res_m1 = (f32)(net.level_res[l] - 1);
        const f32 qx = u * res;
        const f32 qy = v * res;
        const f32 flx = std::floor(qx);
        const f32 fly = std::floor(qy);
        const f32 i0 = flx > res_m1 ? res_m1 : flx;
        const f32 j0 = fly > res_m1 ? res_m1 : fly;
        const f32 fx = qx - flx;
        const f32 fy = qy - fly;
        const f32 i1 = i0 + 1.0f > res_m1 ? res_m1 : i0 + 1.0f;
        const f32 j1 = j0 + 1.0f > res_m1 ? res_m1 : j0 + 1.0f;

        // 每级表基址 = l * per_level，entries = per_level / F（须为 2 的幂）。
        const u32 per_level = (u32)(net.table.size() / levels);
        const u32 entries = per_level / kEncodingFeatures;
        const u32 mask = entries - 1;  // entries 必须是 2 的幂
        if (entries == 0 || (entries & mask) != 0) return false;

        const u32 h00 = Hash3((u32)i0, (u32)j0, l) & mask;
        const u32 h10 = Hash3((u32)i1, (u32)j0, l) & mask;
        const u32 h01 = Hash3((u32)i0, (u32)j1, l) & mask;
        const u32 h11 = Hash3((u32)i1, (u32)j1, l) & mask;
        const f32 w00 = (1.0f - fx) * (1.0f - fy);
        const f32 w10 = fx * (1.0f - fy);
        const f32 w01 = (1.0f - fx) * fy;
        const f32 w11 = fx * fy;
        const size_t base = (size_t)l * per_level;
        for (u32 c = 0; c < kEncodingFeatures; ++c) {
            const f32 f00 = net.table[base + (size_t)h00 * kEncodingFeatures + c];
            const f32 f10 = net.table[base + (size_t)h10 * kEncodingFeatures + c];
            const f32 f01 = net.table[base + (size_t)h01 * kEncodingFeatures + c];
            const f32 f11 = net.table[base + (size_t)h11 * kEncodingFeatures + c];
            feat[l * kEncodingFeatures + c] =
                w00 * f00 + w10 * f10 + w01 * f01 + w11 * f11;
        }
    }
    feat[levels * kEncodingFeatures + 0] = u;
    feat[levels * kEncodingFeatures + 1] = v;
    return true;
}

bool ReferenceForward(const NeuralNetwork& net, const f32* uv2, f32* out,
                      std::vector<f32>& scratch) {
    if (!uv2 || !out || net.layers.empty()) return false;
    const std::size_t cap = DenseScratchWidth(net);
    scratch.resize(cap * 2);
    if (!HashEncode(net, uv2[0], uv2[1], scratch.data())) return false;
    EvaluateDense(net, scratch.data(), scratch.data() + cap, out);
    return true;
}

bool ReferenceForwardDense(const NeuralNetwork& net, std::span<const f32> features,
                           std::span<f32> out, std::vector<f32>& scratch) {
    if (features.size() != net.input_dim || out.size() != net.output_dim ||
        net.layers.empty() || !std::all_of(net.layers.begin(), net.layers.end(),
            [](const LayerDesc& layer) { return layer.kind == LayerKind::Dense; })) {
        return false;
    }
    const std::size_t cap = DenseScratchWidth(net);
    scratch.resize(cap * 2);
    std::copy(features.begin(), features.end(), scratch.begin());
    EvaluateDense(net, scratch.data(), scratch.data() + cap, out.data());
    return true;
}

bool ReferenceForwardConv(const NeuralNetwork& net, const f32* planes_in,
                          u32 width, u32 height, f32* planes_out,
                          std::vector<f32>& scratch) {
    if (net.layers.empty() || width == 0 || height == 0) return false;
    for (const LayerDesc& d : net.layers) {
        if (d.kind != LayerKind::Conv || d.kernel != 3 || d.stride != 1) return false;
    }
    size_t max_c = net.layers.front().in_dim;
    for (const LayerDesc& d : net.layers) max_c = std::max<size_t>(max_c, d.out_dim);

    // 双缓冲平面（各 max_c*w*h，严格不重叠——同 ReferenceForward 的教训）。
    const size_t plane = (size_t)width * height;
    scratch.resize(max_c * plane * 2);
    f32* bufs[2] = {scratch.data(), scratch.data() + max_c * plane};
    std::memcpy(bufs[0], planes_in, (size_t)net.layers.front().in_dim * plane * 4);
    f32* src = bufs[0];
    f32* dst = bufs[1];

    for (const LayerDesc& d : net.layers) {
        const f32* w = net.weights.data() + d.w_offset;
        const f32* b = net.weights.data() + d.b_offset;
        const bool expm1 = (d.flags & 1u) != 0;
        for (u32 y = 0; y < height; ++y) {
            for (u32 x = 0; x < width; ++x) {
                for (u32 o = 0; o < d.out_dim; ++o) {
                    const f32* wo = w + (size_t)o * d.in_dim * 9;
                    f32 acc = b[o];
                    // 累加顺序 c → ky → kx（与 GPU kernel 同序）；边界 = zero-pad
                    // （与 torch Conv2d padding=1 一致，parity 位级对齐）。
                    for (u32 c = 0; c < d.in_dim; ++c) {
                        const f32* wc = wo + (size_t)c * 9;
                        for (int ky = -1; ky <= 1; ++ky) {
                            const int yy = int(y) + ky;
                            if (yy < 0 || yy >= int(height)) continue;
                            for (int kx = -1; kx <= 1; ++kx) {
                                const int xx = int(x) + kx;
                                if (xx < 0 || xx >= int(width)) continue;
                                acc += src[(size_t)c * plane + yy * width + xx] *
                                       wc[(ky + 1) * 3 + (kx + 1)];
                            }
                        }
                    }
                    f32 v = acc;
                    if (expm1) {
                        // net.flags bit0（residual_rgb）：训练组合是
                        // expm1(x_log + net_log) —— 输入 ch0..2 即 log1p(noisy)，
                        // 残差在 log 域相加后再 expm1 出线性 HDR。
                        if ((net.flags & 1u) && o < 3u)
                            v = std::expm1(v + planes_in[(size_t)o * plane + y * width + x]);
                        else
                            v = std::expm1(v);
                    } else if (d.activation == Activation::Relu) v = v > 0.0f ? v : 0.0f;
                    dst[(size_t)o * plane + y * width + x] = v;
                }
            }
        }
        f32* t = src;
        src = dst;
        dst = t;
    }
    std::memcpy(planes_out, src, (size_t)net.output_dim * plane * 4);
    return true;
}

}  // namespace prism::neural

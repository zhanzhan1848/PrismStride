#pragma once

#include "../../Common/PrismNamespace.h"
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace prism::neural {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using f32 = float;

constexpr u32 kPnnMagic = 0x31574E50;   // "PNW1" little-endian
constexpr u32 kPnnVersion = 1;
constexpr u32 kDensePnnVersion = 3;
constexpr u32 kPnnHeaderSize = 32;

enum class Activation : u8 {
    None = 0,
    Relu = 1,
    Sigmoid = 2,
    Tanh = 3,
};

enum class LayerKind : u8 {
    Dense = 0,
    Conv = 1,   // 3×3，stride 1；pad 语义见 flags/注释
};

/// 层描述。v1 层 = Dense 12B 条目；v2 层 = 24B 条目（含 conv 字段）。
struct LayerDesc {
    u32 in_dim = 0;     // dense: 特征维；conv: 输入通道数
    u32 out_dim = 0;    // dense: 输出维；conv: 输出通道数
    Activation activation = Activation::None;
    u8 quant = 0;       // 0 = f32（v1/v2 仅支持 f32）
    // v2 conv 扩展（v1 层全零）
    LayerKind kind = LayerKind::Dense;
    u8 kernel = 0;      // conv: 3
    u8 stride = 0;      // conv: 1
    u8 pad = 0;         // conv: 1 (zero padding)
    u32 flags = 0;      // bit0 = expm1：层输出 = expm1(x)（降噪器末层出线性 HDR）
    // 权重在 weights_ 里的 f32 偏移（解析时推导，不落盘）。
    u32 w_offset = 0;   // dense: W[out][in]；conv: W[out][in][k*k]（row-major）
    u32 b_offset = 0;   // bias 起点
};

/// 解析后的网络。table + weights 都是 f32 平铺数组，可直接整块上传 SSBO。
struct NeuralNetwork {
    u32 version = 0;
    u32 flags = 0;      // v2 头部 reserved 槽复用：bit0 = residual_rgb
                         // （网络输出需加输入 rgb —— 降噪器残差结构）
    u32 input_dim = 0;
    u32 output_dim = 0;
    std::vector<LayerDesc> layers;
    std::vector<u32> level_res;   // hash grid 每级分辨率（编码用，可为空）
    std::vector<f32> table;       // hash grid 参数（L*T*F f32，可为空）
    std::vector<f32> weights;     // 逐层 [W][b] 连续平铺
};

/// Parse a .pnn payload. Failure preserves out and optionally returns a diagnostic.
bool ParsePnn(const u8* data, size_t size, NeuralNetwork& out, std::string* err);

/// 文件加载便捷封装（内部读全量后走 ParsePnn）。
bool LoadPnnFile(const std::string& path, NeuralNetwork& out, std::string* err);

} // namespace prism::neural

#pragma once

#include "../../Core/PnnModel.h"

#include <span>

namespace prism::neural {

/// Evaluate dense layers with pre-encoded features and row-major weights.
bool ReferenceForwardDense(const NeuralNetwork& net, std::span<const f32> features,
                           std::span<f32> out, std::vector<f32>& scratch);

/// CPU 参考前向：hash-encode(u,v) + 逐层前向。uv 为 2 f32，out 至少 output_dim。
/// scratch 供内部暂存（容量 ≥ input_dim 与最大 out_dim），跨帧复用避免重分配。
/// 数值语义 = GPU kernel（同序累加），用于对拍门禁；不是优化路径。
bool ReferenceForward(const NeuralNetwork& net, const f32* uv2, f32* out,
                      std::vector<f32>& scratch);

/// CPU 参考 conv 前向（v2 网络）：输入/输出为平面布局 [c][y][x]（通道外层、
/// 行主序），planes_in 至少 in_channels*w*h f32。边界使用零填充。
/// flags bit0 的末层输出 expm1。仅比较/产出的像素范围由调用方决定。
bool ReferenceForwardConv(const NeuralNetwork& net, const f32* planes_in,
                          u32 width, u32 height, f32* planes_out,
                          std::vector<f32>& scratch);

/// 仅 hash 编码（parity 向量的编码级对拍用）。feat 至少 input_dim。
bool HashEncode(const NeuralNetwork& net, f32 u, f32 v, f32* feat);

}  // namespace prism::neural

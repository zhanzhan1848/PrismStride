#pragma once
// runtime-ui S2：世界点 → 屏幕像素（纯数学；相机矩阵由宿主提供）。
#include "UiTypes.h"
#include <cmath>
#include <optional>

namespace prism::ui
{
    struct UiScreenPoint
    {
        float x = 0.f;
        float y = 0.f;
        float depth = 0.f; ///< NDC z（近小远大常见；用于遮挡淡出/排序）
    };

    /// viewProj：列主序 4x4（与引擎 Transform/CameraAPI 一致）。
    /// 返回 nullopt = 在相机背后或近裁剪外。
    inline std::optional<UiScreenPoint> ProjectWorldToScreen(
        const float viewProj[16], float vpW, float vpH,
        float wx, float wy, float wz)
    {
        if (!viewProj || vpW <= 0.f || vpH <= 0.f) return std::nullopt;
        // clip = M * (wx,wy,wz,1)
        const float x = viewProj[0] * wx + viewProj[4] * wy + viewProj[8] * wz + viewProj[12];
        const float y = viewProj[1] * wx + viewProj[5] * wy + viewProj[9] * wz + viewProj[13];
        const float z = viewProj[2] * wx + viewProj[6] * wy + viewProj[10] * wz + viewProj[14];
        const float w = viewProj[3] * wx + viewProj[7] * wy + viewProj[11] * wz + viewProj[15];
        if (!(w > 1e-5f)) return std::nullopt; // 背后 / 奇异
        const float invW = 1.f / w;
        const float ndcX = x * invW;
        const float ndcY = y * invW;
        const float ndcZ = z * invW;
        if (!IsFiniteF(ndcX) || !IsFiniteF(ndcY) || !IsFiniteF(ndcZ)) return std::nullopt;
        UiScreenPoint p;
        p.x = (ndcX * 0.5f + 0.5f) * vpW;
        p.y = (1.f - (ndcY * 0.5f + 0.5f)) * vpH; // 左上原点
        p.depth = ndcZ;
        return p;
    }
}

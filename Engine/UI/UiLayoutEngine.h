#pragma once
#include "UiDocument.h"
#include <unordered_map>
#include <vector>

namespace prism::ui
{
    struct UiLayoutResult
    {
        /// 节点 id → 物理像素矩形（左上原点）。
        std::unordered_map<UiNodeId, Rect> rects;
        /// 前序节点列表（绘制/命中用）。
        std::vector<UiNodeId> order;
    };

    struct UiLayoutViewport
    {
        float widthPx = 1280.f;     ///< 物理像素
        float heightPx = 720.f;
        float contentScale = 1.f;   ///< DPI 倍率；文档 dp × scale → px
        Insets safeAreaDp{};        ///< 安全区（dp）
    };

    /// 对文档做一次完整布局。width/height 极小时钳到 ≥1，避免除零。
    UiLayoutResult LayoutUiDocument(const UiDocument& doc, const UiLayoutViewport& vp);
}

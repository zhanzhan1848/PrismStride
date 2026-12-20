#pragma once
// runtime-ui S2：3D 标注屏幕位姿 + 贪心防重叠（核心只吃世界坐标；实体/骨骼由宿主解算）。
#include "UiProject.h"
#include <cstdint>
#include <string>
#include <vector>

namespace prism::ui
{
    struct UiWorldAnchorPose
    {
        UiNodeId nodeId;
        float worldX = 0.f, worldY = 0.f, worldZ = 0.f;
        float contentW = 120.f; ///< dp→px 前由布局填；避让用物理像素
        float contentH = 32.f;
        int avoidGroup = 0;
        float fadeNear = 2.f;   ///< 距离（世界单位，宿主可选填 dist）
        float fadeFar = 40.f;
        float distance = 10.f;  ///< 宿主填相机距离；缺省不淡出
    };

    struct UiWorldAnchorScreen
    {
        UiNodeId nodeId;
        float x = 0.f, y = 0.f; ///< 屏幕左上；避让后
        float depth = 0.f;
        float alpha = 1.f;
        bool visible = false;
        float leaderX = 0.f, leaderY = 0.f; ///< 投影原点（引导线起点）
    };

    /// 投影 + 按 depth 近→远贪心推开（同 avoidGroup）；返回屏幕结果。
    std::vector<UiWorldAnchorScreen> ResolveWorldAnchors(
        const float viewProj[16], float vpW, float vpH,
        const std::vector<UiWorldAnchorPose>& poses,
        float minGapPx = 4.f);
}

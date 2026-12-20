#pragma once
// Engine/UI 基础 POD 类型（runtime-ui S1 / T1.2）。
//
// 纯 CPU、无图形 API 依赖。坐标系：屏幕像素，原点左上，x 向右、y 向下。
// 文档里的所有长度单位是 dp（逻辑像素）；布局阶段 × contentScale 转为物理像素，
// 布局结果 / 绘制指令 / 命中测试一律为物理像素。
#include "../Common/PrismNamespace.h"
#include <cstdint>
#include <cstring>
#include <string>

namespace prism::ui
{
    /// 节点 ID：文档内唯一的字符串（诊断/命中/状态都以它为键）。
    using UiNodeId = std::string;

    struct Vec2
    {
        float x = 0.f;
        float y = 0.f;
    };

    /// 四边距（dp 或 px 由上下文决定）。
    struct Insets
    {
        float left = 0.f;
        float top = 0.f;
        float right = 0.f;
        float bottom = 0.f;

        float Horizontal() const { return left + right; }
        float Vertical() const { return top + bottom; }
        bool IsZero() const { return left == 0.f && top == 0.f && right == 0.f && bottom == 0.f; }
    };

    struct Rect
    {
        float x = 0.f;
        float y = 0.f;
        float w = 0.f;
        float h = 0.f;

        float Right() const { return x + w; }
        float Bottom() const { return y + h; }
        /// 半开区间：左/上边界命中，右/下边界不命中（相邻控件无重叠命中）。
        bool Contains(Vec2 p) const { return p.x >= x && p.x < x + w && p.y >= y && p.y < y + h; }
    };

    struct ColorRGBA
    {
        float r = 1.f;
        float g = 1.f;
        float b = 1.f;
        float a = 1.f;

        /// 打包为 RGBA8（内存字节序 R,G,B,A；小端 uint32 的低字节为 R）。
        std::uint32_t Pack() const
        {
            auto q = [](float v) -> std::uint32_t {
                const float c = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
                return static_cast<std::uint32_t>(c * 255.f + 0.5f);
            };
            return q(r) | (q(g) << 8) | (q(b) << 16) | (q(a) << 24);
        }
    };

    /// 位判定有限浮点：引擎全局 -ffast-math（finite-math-only）下 std::isfinite 可能被优化为 true，
    /// 因此用位模式判断 NaN/Inf。
    inline bool IsFiniteF(float v)
    {
        std::uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        return (bits & 0x7F800000u) != 0x7F800000u;
    }

    // ---- 节点类型 -------------------------------------------------------------------------
    enum class UiNodeType : std::uint8_t
    {
        Panel,       ///< 锚点容器：子节点按 anchor/pivot/offset 相对父内容区定位
        Flex,        ///< 弹性容器：子节点按 flexDirection/gap/grow/shrink/wrap 排布
        Text,
        Image,
        Button,
        Slider,
        ProgressBar,
        WorldAnchor,   ///< S2：3D 投影标注（屏幕位姿由 runtime 注入）
        LineChart,     ///< S2：轻量折线
        Gauge,         ///< S2：仪表（弧/条）
        StatusBadge,   ///< S2：告警/状态徽章
        TextInput,     ///< S2/T2.3：文本输入
        ComponentInstance, ///< S3/T3.1：可复用组件实例（展开后替换）
    };

    // ---- 布局枚举 -------------------------------------------------------------------------
    enum class FlexDirection : std::uint8_t { Row, Column };

    /// 主轴分布（justifyContent）。
    enum class FlexJustify : std::uint8_t { Start, Center, End, SpaceBetween, SpaceAround };

    /// 交叉轴对齐（alignItems / alignSelf）。Auto 仅用于 alignSelf，表示沿用容器 alignItems。
    enum class FlexAlign : std::uint8_t { Auto, Start, Center, End, Stretch };

    /// 节点相对父容器的定位方式。Auto：父为 Flex 时参与流式排布，否则按锚点。
    enum class UiLayoutMode : std::uint8_t { Auto, Flow, Anchor };

    /// 锚点位（可组合）。同轴同时置 Left|Right（Top|Bottom）且该轴尺寸为 auto → 拉伸填满。
    enum UiAnchorBits : std::uint8_t
    {
        Anchor_None = 0,
        Anchor_Left = 1u << 0,
        Anchor_Right = 1u << 1,
        Anchor_Top = 1u << 2,
        Anchor_Bottom = 1u << 3,
        Anchor_HCenter = 1u << 4,
        Anchor_VCenter = 1u << 5,
        Anchor_Fill = Anchor_Left | Anchor_Right | Anchor_Top | Anchor_Bottom,
        Anchor_Center = Anchor_HCenter | Anchor_VCenter,
    };

    /// 单节点布局参数（dp）。默认值即「左上角锚点 + auto 尺寸 + 无弹性」。
    struct UiLayout
    {
        // --- 自身定位（相对父）---
        UiLayoutMode mode = UiLayoutMode::Auto;
        std::uint8_t anchor = Anchor_Left | Anchor_Top;
        /// 节点自身的轴心（0..1）。分量 < 0 = 自动：由锚点推导（Right→1, HCenter→0.5, 其余 0）。
        Vec2 pivot{ -1.f, -1.f };
        Vec2 offset{};              ///< 锚点位置上的额外偏移（dp）
        Vec2 size{ -1.f, -1.f };    ///< 分量 < 0 = auto（由内容/拉伸决定）；含 padding（border-box）
        Vec2 minSize{ 0.f, 0.f };
        Vec2 maxSize{ 0.f, 0.f };   ///< 分量 <= 0 = 无上限
        Insets margin{};
        bool visible = true;

        // --- 作为容器（Flex）---
        FlexDirection direction = FlexDirection::Row;
        FlexJustify justify = FlexJustify::Start;
        FlexAlign alignItems = FlexAlign::Stretch; // HUD/面板默认拉满交叉轴（可用 start 覆盖）
        Insets padding{};
        float gap = 0.f;
        bool wrap = false;          ///< Flex：换行；Text：按可用宽度折行

        // --- 作为 Flex 子项 ---
        float grow = 0.f;
        float shrink = 1.f;
        FlexAlign alignSelf = FlexAlign::Auto;
    };

    /// 结构化诊断（缺图/缺字/文档错误…）：code 稳定可检索，nodeId 指向出问题的节点。
    struct UiDiagnostic
    {
        enum class Severity : std::uint8_t { Info, Warning, Error };
        Severity severity = Severity::Warning;
        std::string code;       ///< 如 "image.missing" / "font.glyph_missing" / "font.load_failed"
        UiNodeId nodeId;        ///< 可为空（全局诊断）
        std::string message;
    };

    /// 顶点：位置(px) + UV + 打包 RGBA8。
    struct UIVertex
    {
        float x = 0.f;
        float y = 0.f;
        float u = 0.f;
        float v = 0.f;
        std::uint32_t rgba = 0xFFFFFFFFu;
    };
    static_assert(sizeof(UIVertex) == 20, "UIVertex layout is part of the backend contract");
}

#pragma once
#include "UiDocument.h"
#include "UiLayoutEngine.h"
#include <string>
#include <unordered_map>

namespace prism::ui
{
    enum class UiPointerPhase : std::uint8_t { Move, Down, Up };

    struct UiPointerEvent
    {
        UiPointerPhase phase = UiPointerPhase::Move;
        Vec2 pos{};             ///< 物理像素，左上原点
        int button = 0;         ///< 0=left
    };

    struct UiWidgetState
    {
        bool hovered = false;
        bool pressed = false;
        bool focused = false;
        bool disabled = false;
        float value = 0.f;      ///< Slider / ProgressBar
        std::string text;       ///< TextInput 编辑缓冲（空=用文档属性）
    };

    enum class UiFocusDir : std::uint8_t { Next, Prev, Left, Right, Up, Down };

    struct UiInputResult
    {
        bool consumed = false;          ///< true → 不得穿透到 3D 相机/玩法
        bool visualChanged = false;
        UiNodeId hitId;
        UiNodeId clickedId;             ///< Down→Up 同一控件时置位
        std::vector<UiDiagnostic> diagnostics;
    };

    class UiInputRouter
    {
    public:
        void Reset();
        void SyncDisabled(const UiDocument& doc);
        void ClearHiddenInteractions(const UiLayoutResult& layout);

        /// 命中测试：从前序 order 末尾向前找最深可见交互节点。
        UiNodeId HitTest(const UiDocument& doc, const UiLayoutResult& layout, Vec2 pos) const;

        UiInputResult Process(const UiDocument& doc, const UiLayoutResult& layout,
                              const UiPointerEvent& ev);

        const UiWidgetState* State(const UiNodeId& id) const;
        UiWidgetState& MutableState(const UiNodeId& id);

        UiNodeId FocusedId() const { return focus_id_; }
        bool HasFocus() const { return !focus_id_.empty(); }
        /// Tab / 方向键焦点；返回是否移动了焦点（消费输入）。
        bool MoveFocus(const UiDocument& doc, const UiLayoutResult& layout, UiFocusDir dir);
        void SetFocus(const UiDocument& doc, const UiNodeId& id);
        void ClearFocus();

        /// TextInput：追加码点 / 退格；需已聚焦 TextInput。返回是否消费。
        bool ProcessTextInput(const UiDocument& doc, char32_t codepoint);
        bool ProcessBackspace(const UiDocument& doc);

        /// 手柄焦点预留（S2：空实现返回 false；映射表后补）。
        bool MoveFocusGamepad(const UiDocument& doc, const UiLayoutResult& layout,
                              float axisX, float axisY);

    private:
        static bool IsInteractive(UiNodeType t);
        static bool IsFocusable(UiNodeType t);
        static int FocusOrderOf(const UiNode& n);
        std::unordered_map<UiNodeId, UiWidgetState> states_;
        UiNodeId pressed_id_;
        UiNodeId hover_id_;
        UiNodeId focus_id_;
    };
}

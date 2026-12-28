#pragma once
#include "UiComponent.h"
#include "UiDocument.h"
#include "UiDrawList.h"
#include "UiEvaluator.h"
#include "UiFontAtlas.h"
#include "UiImageStore.h"
#include "UiInput.h"
#include "UiLayoutEngine.h"
#include "UiTheme.h"
#include "UiWorldAnchor.h"

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace prism::ui
{
    struct UiRuntimeEvent
    {
        UiNodeId nodeId;
        std::string type; // "click"
    };

    class UiRuntime
    {
    public:
        bool LoadDocumentJson(std::string_view json, std::string& error);
        bool LoadDocument(UiDocument doc, std::string& error);

        UiFontAtlas& Fonts() { return fonts_; }
        UiImageStore& Images() { return images_; }
        const UiImageStore& Images() const { return images_; }
        /// 追加相对切图搜索根（通常为 .pui.json 所在目录）。
        void AddImageSearchRoot(const std::string& root) { images_.AddSearchRoot(root); }
        const UiDocument& Document() const { return doc_; }
        const UiLayoutResult& LastLayout() const { return layout_; }
        const UiDrawList& DrawList() const { return draw_; }
        const std::vector<UiDiagnostic>& Diagnostics() const { return diags_; }
        UiInputRouter& Input() { return input_; }

        /// 替换绑定上下文；触发绑定重算与脏标。
        void SetBindingContext(UiBindingContext ctx);
        void ClearBindingContext();
        /// 便捷：写叶值 path（点分），创建中间表。
        void SetBindingLeaf(std::string_view path, std::string value);
        const UiBindingContext* BindingContext() const
        {
            return has_context_ ? &context_ : nullptr;
        }

        /// 布局 + 生成绘制指令。viewport 为物理像素。
        /// 仅内容脏时跳过 LayoutUiDocument（A01/C01）。
        void LayoutAndBuild(const UiLayoutViewport& vp);

        /// 处理指针；返回是否消费（拦截 3D）。
        bool ProcessPointer(const UiPointerEvent& ev);

        /// 焦点导航（Tab/方向）；返回是否消费。
        bool MoveFocus(UiFocusDir dir);
        void SetFocus(const UiNodeId& id);
        void ClearFocus();
        UiNodeId FocusedId() const { return input_.FocusedId(); }

        /// TextInput / IME 提交码点与退格；返回是否消费。
        bool ProcessTextInput(char32_t codepoint);
        bool ProcessBackspace();

        /// 手柄焦点预留（死区→方向）。
        bool MoveFocusGamepad(float axisX, float axisY);

        /// 最近一次点击的按钮 id（消费后清空）。
        UiNodeId ConsumeClicked();

        /// 消费一个 UI 事件（FIFO）；无事件返回 false。
        bool ConsumeEvent(UiRuntimeEvent& out);

        /// 测试/遥测：累计全量布局次数（跳过脏标路径不增加）。
        std::uint64_t LayoutPassCount() const { return layout_pass_count_; }
        std::uint64_t DrawPassCount() const { return draw_pass_count_; }

        /// 有效属性（绑定覆盖优先；按值返回避免字面量 def 悬垂引用）。
        std::string EffectiveProp(const UiNode& node, const std::string& key,
                                  std::string_view def) const;

        /// S2：相机 viewProj（列主序）+ WorldAnchor 世界位姿；折线采样。
        void SetViewProjection(const float viewProjColMajor[16]);
        void SetWorldAnchorPose(const UiNodeId& id, float wx, float wy, float wz, float distance = 10.f);
        void ClearWorldAnchorPoses();
        void SetChartSamples(const UiNodeId& id, const float* samples, std::uint32_t count);
        const std::vector<UiWorldAnchorScreen>& LastWorldAnchors() const { return world_screens_; }

        /// S3：主题与组件库。
        void SetTheme(UiTheme theme);
        void ClearTheme();
        bool LoadThemeFile(const char* path, std::string& error);
        const UiTheme* Theme() const { return has_theme_ ? &theme_ : nullptr; }
        void SetComponentLibrary(UiComponentLibrary lib);
        void ClearComponentLibrary();
        bool LoadComponentLibraryFile(const char* path, std::string& error);

    private:
        void RebuildBindings();
        void BuildDrawForNode(const UiNode& node);
        void RebuildDrawOnly();
        void ResolveAndPlaceWorldAnchors();
        void DrawTextInRect(const UiNode& node, const Rect& r, const std::string& text);
        bool ExpandComponentsInPlace(std::string& error);

        UiDocument doc_{};
        UiFontAtlas fonts_;
        UiImageStore images_;
        UiLayoutResult layout_;
        UiDrawList draw_;
        UiInputRouter input_;
        std::vector<UiDiagnostic> diags_;
        UiNodeId pending_click_;
        UiLayoutViewport last_vp_{};
        bool has_last_vp_ = false;

        UiBindingContext context_{};
        bool has_context_ = false;
        UiPropOverrides overrides_;
        bool layout_dirty_ = true;
        bool draw_dirty_ = true;
        std::uint64_t layout_pass_count_ = 0;
        std::uint64_t draw_pass_count_ = 0;
        std::deque<UiRuntimeEvent> events_;

        std::array<float, 16> view_proj_{};
        bool has_view_proj_ = false;
        std::unordered_map<UiNodeId, UiWorldAnchorPose> world_poses_;
        std::vector<UiWorldAnchorScreen> world_screens_;
        std::unordered_map<UiNodeId, std::vector<float>> chart_samples_;

        UiTheme theme_{};
        bool has_theme_ = false;
        UiComponentLibrary component_lib_{};
    };
}

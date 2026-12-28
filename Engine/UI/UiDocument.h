#pragma once
// `.pui.json` 文档模型（schemaVersion 2；v1 向下兼容加载）。零第三方 JSON 依赖：
// 内部是约 200 行手写递归下降解析器，仅覆盖夹具子集（标准 JSON 全集可解析，深度限制 64）。
//
// 文档形态：
//   { "schemaVersion": 2, "name": "hud",
//     "root": { "id": "...", "type": "Panel|Flex|Text|Image|Button|Slider|ProgressBar|StackPanel(v1)",
//               "properties": { "text": "...", "anchor": "left|top", "gap": "8", ... },
//               "layout": { ... 可选，与 properties 里的布局键等价 ... },
//               "bindings": [ { "path": "player.hp", "property": "text" } ],
//               "children": [ ... ] } }
//
// 布局键（可写在 properties 或 layout 对象里，值可为 JSON 字符串/数字/布尔/数字数组，
// 与 C# 编辑器的「属性均为字符串」约定兼容；序列化统一写回 properties 的字符串）：
//   layoutMode  auto|flow|anchor      自身定位方式（默认 auto：父为 Flex→流式，否则锚点）
//   flexDirection row|column          Flex 容器方向（v1 StackPanel 默认 column）
//   justify (justifyContent)          start|center|end|space-between|space-around
//   alignItems / alignSelf            start|center|end|stretch（alignSelf 另有 auto）
//   gap  padding  margin              dp；padding/margin：1 值=四边，2 值=水平,垂直，4 值=左,上,右,下
//   anchor       left|right|top|bottom|hcenter|vcenter|center|fill 以 '|' 或 ',' 组合
//   pivot  offset  "x,y"              pivot 缺省由锚点推导
//   width height minWidth minHeight maxWidth maxHeight   dp；width/height 缺省=auto
//   grow (flexGrow)  shrink (flexShrink)  wrap (flexWrap)  visible
// 其余键（text/fontSize/color/background/value/min/max/image/enabled/…）留在 properties。
#include "UiTypes.h"

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace prism::ui
{
    /// 本版本支持的最高 schemaVersion（与 PrimalEditor_Avalonia UiDocument.CurrentSchemaVersion 对齐）。
    inline constexpr int kUiSchemaVersion = 2;

    struct UiBinding
    {
        std::string path;       ///< 数据上下文路径，如 "player.health"
        std::string property;   ///< 目标属性，如 "text"
    };

    struct UiNode
    {
        UiNodeId id;
        UiNodeType type = UiNodeType::Panel;
        /// 非布局属性（字符串形式，键有序 → 序列化确定性）。
        std::map<std::string, std::string> properties;
        UiLayout layout;
        std::vector<UiBinding> bindings;    ///< S1 仅保真往返；求值见 T2.1
        std::vector<UiNode> children;

        /// 取属性字符串；缺省返回 def（按值返回，避免绑定字面量临时对象产生悬垂引用）。
        std::string Prop(const std::string& key, std::string_view def) const;
        bool HasProp(const std::string& key) const { return properties.find(key) != properties.end(); }
    };

    struct UiDocument
    {
        int schemaVersion = kUiSchemaVersion;
        std::string name = "hud";
        UiNode root;
        /// S3：可选主题名（资源查找由宿主完成）；内嵌组件表。
        std::string theme;
        std::map<std::string, UiNode> components;
    };

    /// 解析 `.pui.json`。失败（语法错误 / schemaVersion 高于 kUiSchemaVersion / 未知类型 /
    /// 空或重复 ID）返回 false 并写 error，out 保持不变。schemaVersion 过高时不静默降级、
    /// 也不应被调用方覆写回盘。
    bool ParseUiDocument(std::string_view json, UiDocument& out, std::string& error);

    /// 序列化为 schemaVersion=kUiSchemaVersion 的 JSON（缩进 2 空格，键序确定）。
    std::string SerializeUiDocument(const UiDocument& doc);

    /// 校验：空 ID / 重复 ID。错误追加到 errors；无错误返回 true。
    bool ValidateUiDocument(const UiDocument& doc, std::vector<std::string>& errors);

    /// 前序遍历所有节点（含根）。
    template <typename Fn>
    void ForEachNode(const UiNode& node, Fn&& fn)
    {
        fn(node);
        for (const UiNode& c : node.children) ForEachNode(c, fn);
    }

    const char* UiNodeTypeName(UiNodeType t);

    // ---- 属性值解析（共享给布局/绘制；失败返回 false 且不改 out）----
    bool ParseUiFloat(std::string_view s, float& out);
    bool ParseUiBool(std::string_view s, bool& out);
    /// "#RGB" "#RRGGBB" "#RRGGBBAA"
    bool ParseUiColor(std::string_view s, ColorRGBA& out);
    bool ParseUiVec2(std::string_view s, Vec2& out);
    /// 1/2/4 值，规则见文件头。
    bool ParseUiInsets(std::string_view s, Insets& out);
    bool ParseUiAnchor(std::string_view s, std::uint8_t& out);

    /// 将单个布局属性键写回 UiLayout（绑定脏标触发布局时用）。未知键返回 false。
    bool ApplyUiLayoutProperty(UiLayout& layout, const std::string& key, const std::string& value);
}

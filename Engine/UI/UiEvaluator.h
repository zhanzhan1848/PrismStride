#pragma once
// runtime-ui S2 T2.1：绑定求值（与 C# UiEvaluator 同语义）。
// OneWay context → UI；缺失保静态 + BindingStatus=missing；绑定优先于静态值。
#include "UiDocument.h"

#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace prism::ui
{
    /// 嵌套字典上下文：叶为字符串（调用方已格式化）或再嵌套表。
    struct UiBindingContext
    {
        enum class Kind : std::uint8_t { Nil, String, Table };
        Kind kind = Kind::Nil;
        std::string str;
        std::map<std::string, UiBindingContext> table;

        static UiBindingContext MakeString(std::string s)
        {
            UiBindingContext c;
            c.kind = Kind::String;
            c.str = std::move(s);
            return c;
        }
        static UiBindingContext MakeTable()
        {
            UiBindingContext c;
            c.kind = Kind::Table;
            return c;
        }

        UiBindingContext& Child(const std::string& key)
        {
            if (kind != Kind::Table) { kind = Kind::Table; str.clear(); }
            return table[key];
        }
    };

    /// 节点运行时属性覆盖（不改持久 UiDocument）。
    using UiPropOverrides = std::unordered_map<UiNodeId, std::map<std::string, std::string>>;

    struct UiBindingApplyResult
    {
        UiPropOverrides overrides;
        /// path → "ok" | "missing"（按节点聚合进 diagnostics 由调用方完成）。
        std::vector<UiDiagnostic> diagnostics;
        /// 是否触及会影响布局的属性（width/gap/…）；仅 text/value/color 等为 false。
        bool layoutDirty = false;
        /// 是否有任意绑定写入（绘制侧需刷新）。
        bool drawDirty = false;
        std::uint32_t appliedOk = 0;
        std::uint32_t appliedMissing = 0;
    };

    /// 点分路径解析；命中叶字符串写入 out。表中途或缺段返回 false。
    bool TryResolveBindingPath(const UiBindingContext& root, std::string_view path, std::string& out);

    /// 数字/布尔 → 不变文化字符串（对齐 C#）。
    std::string FormatBindingNumber(double n);
    std::string FormatBindingBool(bool b);

    /// 对文档应用绑定；不修改 doc。layout 相关属性键见实现。
    UiBindingApplyResult ApplyUiBindings(const UiDocument& doc, const UiBindingContext* context);

    /// 属性键是否触发布局（脏标门）。
    bool IsUiLayoutProperty(std::string_view prop);
}

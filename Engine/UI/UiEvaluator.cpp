#include "UiEvaluator.h"

#include <charconv>
#include <cmath>
#include <cstdio>

namespace prism::ui
{
    namespace
    {
        void SplitPath(std::string_view path, std::vector<std::string>& out)
        {
            out.clear();
            std::size_t start = 0;
            while (start < path.size())
            {
                const std::size_t dot = path.find('.', start);
                if (dot == std::string_view::npos)
                {
                    out.emplace_back(path.substr(start));
                    break;
                }
                out.emplace_back(path.substr(start, dot - start));
                start = dot + 1;
            }
        }

        void WalkApply(const UiNode& node, const UiBindingContext* context, UiBindingApplyResult& result)
        {
            for (const auto& b : node.bindings)
            {
                std::string value;
                const bool found = context && TryResolveBindingPath(*context, b.path, value);
                UiDiagnostic d;
                d.severity = found ? UiDiagnostic::Severity::Info : UiDiagnostic::Severity::Warning;
                d.code = found ? "binding.ok" : "binding.missing";
                d.nodeId = node.id;
                d.message = b.path;
                result.diagnostics.push_back(std::move(d));
                if (!found)
                {
                    ++result.appliedMissing;
                    continue;
                }
                ++result.appliedOk;
                result.overrides[node.id][b.property] = value;
                result.drawDirty = true;
                if (IsUiLayoutProperty(b.property))
                    result.layoutDirty = true;
            }
            for (const auto& c : node.children)
                WalkApply(c, context, result);
        }
    }

    bool IsUiLayoutProperty(std::string_view prop)
    {
        return prop == "width" || prop == "height" || prop == "minWidth" || prop == "minHeight"
            || prop == "maxWidth" || prop == "maxHeight" || prop == "gap" || prop == "padding"
            || prop == "margin" || prop == "flexDirection" || prop == "justify"
            || prop == "justifyContent" || prop == "alignItems" || prop == "alignSelf"
            || prop == "grow" || prop == "flexGrow" || prop == "shrink" || prop == "flexShrink"
            || prop == "wrap" || prop == "flexWrap" || prop == "anchor" || prop == "pivot"
            || prop == "offset" || prop == "layoutMode" || prop == "visible";
    }

    std::string FormatBindingNumber(double n)
    {
        if (!IsFiniteF(static_cast<float>(n)) && !std::isfinite(n))
            return "0";
        // 与 C# "R" 近似：去掉无意义尾零；整数无小数点。
        char buf[64];
        if (n == static_cast<double>(static_cast<long long>(n))
            && n >= -9.0e15 && n <= 9.0e15)
        {
            std::snprintf(buf, sizeof buf, "%lld", static_cast<long long>(n));
            return buf;
        }
        std::snprintf(buf, sizeof buf, "%.15g", n);
        return buf;
    }

    std::string FormatBindingBool(bool b) { return b ? "true" : "false"; }

    bool TryResolveBindingPath(const UiBindingContext& root, std::string_view path, std::string& out)
    {
        out.clear();
        if (path.empty()) return false;
        std::vector<std::string> segs;
        SplitPath(path, segs);
        if (segs.empty()) return false;
        const UiBindingContext* cur = &root;
        for (std::size_t i = 0; i < segs.size(); ++i)
        {
            if (cur->kind != UiBindingContext::Kind::Table) return false;
            auto it = cur->table.find(segs[i]);
            if (it == cur->table.end()) return false;
            cur = &it->second;
        }
        if (cur->kind != UiBindingContext::Kind::String) return false;
        out = cur->str;
        return true;
    }

    UiBindingApplyResult ApplyUiBindings(const UiDocument& doc, const UiBindingContext* context)
    {
        UiBindingApplyResult result;
        WalkApply(doc.root, context, result);
        return result;
    }
}

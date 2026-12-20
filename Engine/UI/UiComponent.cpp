#include "UiComponent.h"

#include <fstream>
#include <sstream>

namespace prism::ui
{
    namespace
    {
        UiNode CloneNode(const UiNode& src)
        {
            UiNode n = src;
            n.children.clear();
            for (const auto& c : src.children)
                n.children.push_back(CloneNode(c));
            return n;
        }

        void RemapIds(UiNode& n, const std::string& prefix)
        {
            n.id = prefix + "/" + n.id;
            for (auto& c : n.children)
                RemapIds(c, prefix);
        }

        UiNode* FindByRelativeId(UiNode& root, std::string_view rel)
        {
            if (rel.empty() || rel == root.id || rel == ".") return &root;
            // 相对模板原始 id（展开前）；展开后 id 为 prefix/orig
            const std::string needle(rel);
            UiNode* found = nullptr;
            auto walk = [&](auto&& self, UiNode& n) -> void {
                if (found) return;
                // 匹配末段或全相对路径
                const bool exact = n.id == needle;
                const bool suffix = n.id.size() > needle.size()
                    && n.id.compare(n.id.size() - needle.size(), needle.size(), needle) == 0
                    && n.id[n.id.size() - needle.size() - 1] == '/';
                if (exact || suffix)
                    found = &n;
                for (auto& c : n.children) self(self, c);
            };
            walk(walk, root);
            return found;
        }

        void ApplyInstanceOverrides(UiNode& root, const std::map<std::string, std::string>& props)
        {
            for (const auto& [k, v] : props)
            {
                if (k == "component") continue;
                const auto dot = k.find('.');
                if (dot == std::string::npos)
                {
                    root.properties[k] = v;
                    continue;
                }
                const std::string childId = k.substr(0, dot);
                const std::string prop = k.substr(dot + 1);
                if (UiNode* child = FindByRelativeId(root, childId))
                    child->properties[prop] = v;
            }
        }

        bool ExpandNode(UiNode& node, const UiComponentLibrary& lib,
                        std::unordered_set<std::string>& stack,
                        UiComponentExpandResult& result)
        {
            // 先展开子树
            for (auto& c : node.children)
            {
                if (!ExpandNode(c, lib, stack, result))
                    return false;
            }

            if (node.type != UiNodeType::ComponentInstance)
                return true;

            const std::string& name = node.Prop("component", "");
            if (name.empty())
            {
                UiDiagnostic d;
                d.severity = UiDiagnostic::Severity::Error;
                d.code = "component.missing_name";
                d.nodeId = node.id;
                d.message = "ComponentInstance missing properties.component";
                result.diagnostics.push_back(d);
                result.ok = false;
                return false;
            }
            if (stack.count(name))
            {
                UiDiagnostic d;
                d.severity = UiDiagnostic::Severity::Error;
                d.code = "component.cycle";
                d.nodeId = node.id;
                d.message = "component cycle involving '" + name + "'";
                result.diagnostics.push_back(d);
                result.ok = false;
                return false;
            }
            auto it = lib.components.find(name);
            if (it == lib.components.end())
            {
                UiDiagnostic d;
                d.severity = UiDiagnostic::Severity::Error;
                d.code = "component.missing";
                d.nodeId = node.id;
                d.message = "unknown component '" + name + "'";
                result.diagnostics.push_back(d);
                result.ok = false;
                return false;
            }

            stack.insert(name);
            UiNode expanded = CloneNode(it->second);
            const std::string instanceId = node.id;
            // 根保留实例 id；子孙加前缀
            const std::string origRootId = expanded.id;
            RemapIds(expanded, instanceId);
            // RemapIds 把根也变成 instanceId/orig — 改回 instanceId
            expanded.id = instanceId;
            for (auto& c : expanded.children)
            {
                // 子节点已是 instanceId/origChild；保持
                (void)c;
            }
            ApplyInstanceOverrides(expanded, node.properties);
            // 把模板根上误 remap 的情况：子节点 id 已正确

            if (!ExpandNode(expanded, lib, stack, result))
            {
                stack.erase(name);
                return false;
            }
            stack.erase(name);

            // 保留实例上的布局相关 properties 覆盖到根（已在 ApplyInstanceOverrides）
            node = std::move(expanded);
            ++result.expanded;
            (void)origRootId;
            return true;
        }
    }

    bool LoadUiComponentLibraryFile(const char* path, UiComponentLibrary& out, std::string& error)
    {
        if (!path || !*path) { error = "component library path empty"; return false; }
        std::ifstream in(path, std::ios::binary);
        if (!in) { error = std::string("cannot open component library: ") + path; return false; }
        std::ostringstream ss;
        ss << in.rdbuf();
        return ParseUiComponentLibrary(ss.str(), out, error);
    }

    void MergeUiComponentLibrary(UiComponentLibrary& dst, const UiComponentLibrary& src)
    {
        for (const auto& kv : src.components)
            dst.components[kv.first] = kv.second;
    }

    UiComponentExpandResult ExpandUiComponents(UiDocument& doc, const UiComponentLibrary& lib)
    {
        UiComponentExpandResult result;
        UiComponentLibrary merged = lib;
        for (const auto& kv : doc.components)
            merged.components.emplace(kv.first, kv.second);

        std::unordered_set<std::string> stack;
        if (!ExpandNode(doc.root, merged, stack, result))
            result.ok = false;
        return result;
    }
}

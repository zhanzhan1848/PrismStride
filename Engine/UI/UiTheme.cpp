#include "UiTheme.h"
#include "UiDocument.h"

#include <fstream>
#include <sstream>

namespace prism::ui
{
    bool LoadUiThemeFile(const char* path, UiTheme& out, std::string& error)
    {
        if (!path || !*path) { error = "theme path empty"; return false; }
        std::ifstream in(path, std::ios::binary);
        if (!in) { error = std::string("cannot open theme: ") + path; return false; }
        std::ostringstream ss;
        ss << in.rdbuf();
        return ParseUiTheme(ss.str(), out, error);
    }

    void ResolveUiTheme(UiTheme& theme, std::vector<UiDiagnostic>& diags)
    {
        theme.resolvedRoles.clear();
        for (const auto& [role, props] : theme.roles)
        {
            auto& dst = theme.resolvedRoles[role];
            for (const auto& [key, raw] : props)
            {
                if (!raw.empty() && raw[0] == '$')
                {
                    const std::string tok = raw.substr(1);
                    auto it = theme.tokens.find(tok);
                    if (it == theme.tokens.end())
                    {
                        UiDiagnostic d;
                        d.severity = UiDiagnostic::Severity::Warning;
                        d.code = "theme.missing_token";
                        d.message = "theme '" + theme.name + "' role '" + role + "'." + key
                            + " references missing token $" + tok;
                        diags.push_back(d);
                        dst[key] = raw; // 保留原文，不静默填色
                    }
                    else
                        dst[key] = it->second;
                }
                else
                    dst[key] = raw;
            }
        }
    }

    const std::string* TryThemeRoleProp(const UiTheme& theme, UiNodeType type, const std::string& key)
    {
        const char* role = UiNodeTypeName(type);
        auto rit = theme.resolvedRoles.find(role);
        if (rit == theme.resolvedRoles.end())
        {
            // 未 Resolve 时尝试 roles 原文
            auto raw = theme.roles.find(role);
            if (raw == theme.roles.end()) return nullptr;
            auto pit = raw->second.find(key);
            return pit == raw->second.end() ? nullptr : &pit->second;
        }
        auto pit = rit->second.find(key);
        return pit == rit->second.end() ? nullptr : &pit->second;
    }
}

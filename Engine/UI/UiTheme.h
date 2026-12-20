#pragma once
// runtime-ui S3/T3.1：.ptheme.json 主题（token + 按控件类型的 role 默认）。
#include "UiTypes.h"

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace prism::ui
{
    inline constexpr int kUiThemeSchemaVersion = 1;

    struct UiTheme
    {
        int schemaVersion = kUiThemeSchemaVersion;
        std::string name;
        /// token 名 → 字面值（颜色/字号等字符串）。
        std::map<std::string, std::string> tokens;
        /// 控件类型名 → 属性默认（值可为 "$token" 或字面）。
        std::map<std::string, std::map<std::string, std::string>> roles;
        /// 加载/解析后预展开的 role 字面值（无 $）。
        std::map<std::string, std::map<std::string, std::string>> resolvedRoles;
    };

    /// 解析 `.ptheme.json`。失败写 error，out 不变。
    bool ParseUiTheme(std::string_view json, UiTheme& out, std::string& error);
    bool LoadUiThemeFile(const char* path, UiTheme& out, std::string& error);

    /// 展开 roles 中的 $token → resolvedRoles；缺 token 追加诊断。
    void ResolveUiTheme(UiTheme& theme, std::vector<UiDiagnostic>& diags);

    /// 取已解析 role 属性；无则返回 nullptr。
    const std::string* TryThemeRoleProp(const UiTheme& theme, UiNodeType type, const std::string& key);
}

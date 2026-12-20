#pragma once
// runtime-ui S3/T3.1：可复用组件库与 ComponentInstance 展开。
#include "UiDocument.h"

#include <map>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace prism::ui
{
    inline constexpr int kUiComponentLibSchemaVersion = 1;

    struct UiComponentLibrary
    {
        int schemaVersion = kUiComponentLibSchemaVersion;
        std::map<std::string, UiNode> components; ///< 名 → 模板根
    };

    /// 解析 `.pui.comp.json` 或文档内嵌同形 `{ "components": { ... } }`。
    bool ParseUiComponentLibrary(std::string_view json, UiComponentLibrary& out, std::string& error);
    bool LoadUiComponentLibraryFile(const char* path, UiComponentLibrary& out, std::string& error);

    /// 合并库（同名后者覆盖）。
    void MergeUiComponentLibrary(UiComponentLibrary& dst, const UiComponentLibrary& src);

    struct UiComponentExpandResult
    {
        bool ok = true;
        std::vector<UiDiagnostic> diagnostics;
        std::uint32_t expanded = 0;
    };

    /// 就地展开文档树中所有 ComponentInstance；循环引用 → ok=false。
    /// 实例 properties 中除 `component` 外的键按 "childId.prop" 或 "prop"（根）覆盖。
    UiComponentExpandResult ExpandUiComponents(UiDocument& doc, const UiComponentLibrary& lib);
}

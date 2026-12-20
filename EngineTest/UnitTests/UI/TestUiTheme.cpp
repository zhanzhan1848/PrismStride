// runtime-ui S3/T3.1：主题 role、实例覆盖不被冲掉、组件展开与循环拒绝
#include "UI/UiComponent.h"
#include "UI/UiRuntime.h"
#include "UI/UiTheme.h"

#include <filesystem>
#include <iostream>
#include <string>

using namespace prism::ui;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::cerr << "FAIL: " << (msg) << "\n"; ++g_failures; } \
} while (0)

static std::string RepoFile(const char* rel)
{
    // 测试可从任意 cwd 运行：相对源树探测
    namespace fs = std::filesystem;
    fs::path p = fs::current_path();
    for (int i = 0; i < 8; ++i)
    {
        const auto cand = p / rel;
        if (fs::exists(cand)) return cand.string();
        if (!p.has_parent_path() || p == p.parent_path()) break;
        p = p.parent_path();
    }
    return rel;
}

int main()
{
    const std::string themePath = RepoFile("Testing/RuntimeUI/themes/game_dark_hud.ptheme.json");
    const std::string industrialPath = RepoFile("Testing/RuntimeUI/themes/industrial_dark.ptheme.json");
    const std::string a11yPath = RepoFile("Testing/RuntimeUI/themes/a11y_high_contrast.ptheme.json");
    const std::string compPath = RepoFile("Testing/RuntimeUI/components/status_card.pui.comp.json");

    // ---- 三套主题可解析 ----
    {
        for (const auto& path : { themePath, industrialPath, a11yPath })
        {
            UiTheme t;
            std::string err;
            CHECK(LoadUiThemeFile(path.c_str(), t, err), err.empty() ? path : err);
            std::vector<UiDiagnostic> d;
            ResolveUiTheme(t, d);
            CHECK(!t.resolvedRoles.empty(), "resolved roles " + path);
            CHECK(t.resolvedRoles.count("Button") == 1, "Button role " + path);
        }
    }

    // ---- 缺 token 诊断 ----
    {
        const char* bad = R"({
          "schemaVersion":1,"name":"bad",
          "tokens":{},
          "roles":{"Text":{"color":"$missing.color"}}
        })";
        UiTheme t;
        std::string err;
        CHECK(ParseUiTheme(bad, t, err), err);
        std::vector<UiDiagnostic> d;
        ResolveUiTheme(t, d);
        bool found = false;
        for (const auto& x : d) if (x.code == "theme.missing_token") found = true;
        CHECK(found, "missing_token diagnostic");
    }

    // ---- 主题不冲实例/静态属性；切换主题改未覆盖项 ----
    {
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadThemeFile(themePath.c_str(), err), err);
        const char* json = R"({
          "schemaVersion":2,"name":"t",
          "root":{"id":"root","type":"Panel","children":[
            {"id":"t1","type":"Text","properties":{"text":"Hello","color":"#FF00FFFF"}},
            {"id":"t2","type":"Text","properties":{"text":"Themed"}}
          ]}
        })";
        CHECK(rt.LoadDocumentJson(json, err), err);
        UiNode probe;
        // EffectiveProp via 文档节点
        const UiNode* t1 = nullptr;
        const UiNode* t2 = nullptr;
        ForEachNode(rt.Document().root, [&](const UiNode& n) {
            if (n.id == "t1") t1 = &n;
            if (n.id == "t2") t2 = &n;
        });
        CHECK(t1 && t2, "nodes");
        CHECK(rt.EffectiveProp(*t1, "color", "") == "#FF00FFFF", "instance color kept");
        const std::string themed = rt.EffectiveProp(*t2, "color", "");
        CHECK(themed == "#F5F7FAFF", "theme color applied");

        CHECK(rt.LoadThemeFile(a11yPath.c_str(), err), err);
        CHECK(rt.EffectiveProp(*t1, "color", "") == "#FF00FFFF", "override survives theme switch");
        CHECK(rt.EffectiveProp(*t2, "color", "") == "#FFFFFFFF", "theme switch updates unscoped");
    }

    // ---- 组件展开 + 实例覆盖 ----
    {
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadComponentLibraryFile(compPath.c_str(), err), err);
        const char* json = R"({
          "schemaVersion":2,"name":"comp",
          "root":{"id":"root","type":"Panel","children":[
            {"id":"cardA","type":"ComponentInstance",
             "properties":{"component":"StatusCard","title.text":"泵 P-101","badge.text":"告警"}}
          ]}
        })";
        CHECK(rt.LoadDocumentJson(json, err), err);
        bool hasTitle = false, hasBadge = false, hasInstance = false;
        ForEachNode(rt.Document().root, [&](const UiNode& n) {
            if (n.type == UiNodeType::ComponentInstance) hasInstance = true;
            if (n.id == "cardA/title" || (n.id.find("title") != std::string::npos && n.type == UiNodeType::Text))
            {
                if (n.Prop("text", "") == "泵 P-101") hasTitle = true;
            }
            if (n.type == UiNodeType::StatusBadge && n.Prop("text", "") == "告警") hasBadge = true;
        });
        CHECK(!hasInstance, "ComponentInstance expanded away");
        CHECK(hasTitle, "title override");
        CHECK(hasBadge, "badge override");
        CHECK(rt.Document().root.children.size() == 1, "one card root");
        CHECK(rt.Document().root.children[0].id == "cardA", "instance id kept");
    }

    // ---- 循环引用拒绝 ----
    {
        UiDocument doc;
        doc.schemaVersion = 2;
        doc.name = "cycle";
        doc.components["A"] = UiNode{};
        doc.components["A"].id = "a";
        doc.components["A"].type = UiNodeType::ComponentInstance;
        doc.components["A"].properties["component"] = "B";
        doc.components["B"] = UiNode{};
        doc.components["B"].id = "b";
        doc.components["B"].type = UiNodeType::ComponentInstance;
        doc.components["B"].properties["component"] = "A";
        doc.root.id = "root";
        doc.root.type = UiNodeType::ComponentInstance;
        doc.root.properties["component"] = "A";

        UiComponentLibrary empty;
        const auto r = ExpandUiComponents(doc, empty);
        CHECK(!r.ok, "cycle rejected");
        bool cycle = false;
        for (const auto& d : r.diagnostics) if (d.code == "component.cycle") cycle = true;
        CHECK(cycle, "cycle diagnostic");
    }

    if (g_failures)
    {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cerr << "UnitTestUiTheme OK\n";
    return 0;
}

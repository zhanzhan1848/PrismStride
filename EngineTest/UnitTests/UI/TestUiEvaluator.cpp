// runtime-ui S2 T2.1：绑定求值 + 脏标（对齐 C# UiEvaluator 语义）。
#include "Engine/UI/UiEvaluator.h"
#include "Engine/UI/UiRuntime.h"

#include <iostream>
#include <string>

namespace
{
    int g_failures = 0;
#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::cerr << "CHECK FAILED: " << msg << " (line " << __LINE__    \
                      << ")\n";                                              \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)
}

int main()
{
    using namespace prism::ui;

    // ---- TryResolvePath / ApplyBindings（命中优先、缺失保静态）----
    {
        UiBindingContext ctx = UiBindingContext::MakeTable();
        auto& player = ctx.Child("player");
        player.Child("health") = UiBindingContext::MakeString(FormatBindingNumber(87.5));
        player.Child("alive") = UiBindingContext::MakeString(FormatBindingBool(true));

        std::string v;
        CHECK(TryResolveBindingPath(ctx, "player.health", v) && v == "87.5", "health path");
        CHECK(TryResolveBindingPath(ctx, "player.alive", v) && v == "true", "alive path");
        CHECK(!TryResolveBindingPath(ctx, "player.missing", v), "missing path");

        const char* json = R"JSON(
{"schemaVersion":2,"name":"t","root":{"id":"root","type":"Flex","children":[
  {"id":"health","type":"Text","properties":{"text":"HP --","width":"100","height":"24"},
   "bindings":[{"path":"player.health","property":"text"}]},
  {"id":"btn","type":"Button","properties":{"text":"Attack","width":"80","height":"32"}}
]}}
)JSON";
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(json, err), err);
        rt.SetBindingContext(ctx);
        UiLayoutViewport vp{ 320, 180, 1.f, {} };
        rt.LayoutAndBuild(vp);
        CHECK(rt.EffectiveProp(rt.Document().root.children[0], "text", "") == "87.5", "binding wins");
        CHECK(rt.EffectiveProp(rt.Document().root.children[1], "text", "") == "Attack", "static kept");
        bool missingFlag = false;
        for (const auto& d : rt.Diagnostics())
            if (d.code == "binding.missing") missingFlag = true;
        CHECK(!missingFlag, "no missing when context complete");
    }

    // ---- 缺失：保静态 + 诊断 ----
    {
        const char* json = R"JSON(
{"schemaVersion":2,"name":"t","root":{"id":"health","type":"Text",
 "properties":{"text":"HP --","width":"80","height":"24"},
 "bindings":[{"path":"player.health","property":"text"}]}}
)JSON";
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(json, err), err);
        UiLayoutViewport vp{ 200, 100, 1.f, {} };
        rt.LayoutAndBuild(vp);
        CHECK(rt.EffectiveProp(rt.Document().root, "text", "") == "HP --", "static on missing");
        bool missing = false;
        for (const auto& d : rt.Diagnostics())
            if (d.code == "binding.missing") missing = true;
        CHECK(missing, "missing flagged");
    }

    // ---- 类型格式 ----
    {
        CHECK(FormatBindingNumber(3.5) == "3.5", "double");
        CHECK(FormatBindingNumber(42.0) == "42", "int-like");
        CHECK(FormatBindingBool(false) == "false", "bool");
    }

    // ---- 脏标：100 次 text 更新不增加 layout 次数 ----
    {
        const char* json = R"JSON(
{"schemaVersion":2,"name":"t","root":{"id":"hp","type":"Text",
 "properties":{"text":"0","width":"120","height":"24"},
 "bindings":[{"path":"v","property":"text"}]}}
)JSON";
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(json, err), err);
        UiLayoutViewport vp{ 200, 100, 1.f, {} };
        rt.SetBindingLeaf("v", "0");
        rt.LayoutAndBuild(vp);
        const auto layouts0 = rt.LayoutPassCount();
        const auto draws0 = rt.DrawPassCount();
        for (int i = 1; i <= 100; ++i)
        {
            rt.SetBindingLeaf("v", FormatBindingNumber(static_cast<double>(i)));
            rt.LayoutAndBuild(vp);
        }
        CHECK(rt.LayoutPassCount() == layouts0, "text updates skip layout");
        CHECK(rt.DrawPassCount() >= draws0 + 100, "draw refreshes each update");
        CHECK(rt.EffectiveProp(rt.Document().root, "text", "") == "100", "final value");
    }

    // ---- 点击事件一次 ----
    {
        const char* json = R"JSON(
{"schemaVersion":2,"name":"t","root":{"id":"btn","type":"Button",
 "properties":{"text":"Go","width":"100","height":"40","layoutMode":"anchor","anchor":"left|top"}}}
)JSON";
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(json, err), err);
        UiLayoutViewport vp{ 200, 100, 1.f, {} };
        rt.LayoutAndBuild(vp);
        auto it = rt.LastLayout().rects.find("btn");
        CHECK(it != rt.LastLayout().rects.end(), "btn rect");
        if (it != rt.LastLayout().rects.end())
        {
            UiPointerEvent down;
            down.phase = UiPointerPhase::Down;
            down.pos = { it->second.x + it->second.w * 0.5f, it->second.y + it->second.h * 0.5f };
            CHECK(rt.ProcessPointer(down), "down consumes");
            UiPointerEvent up = down;
            up.phase = UiPointerPhase::Up;
            rt.ProcessPointer(up);
            UiRuntimeEvent ev;
            CHECK(rt.ConsumeEvent(ev), "event present");
            CHECK(ev.type == "click" && ev.nodeId == "btn", "click id");
            CHECK(!rt.ConsumeEvent(ev), "single fire");
        }
    }

    if (g_failures)
    {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cerr << "UnitTestUiEvaluator OK\n";
    return 0;
}

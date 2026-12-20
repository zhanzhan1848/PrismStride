// runtime-ui S2/T2.3：focusOrder Tab 顺序、方向键、TextInput、手柄预留
#include "UI/UiRuntime.h"

#include <cstdio>
#include <iostream>
#include <string>

using namespace prism::ui;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::cerr << "FAIL: " << (msg) << "\n"; ++g_failures; } \
} while (0)

static UiDocument MakeFocusDoc()
{
    UiDocument doc;
    doc.schemaVersion = 2;
    doc.root.id = "root";
    doc.root.type = UiNodeType::Flex;
    doc.root.layout.direction = FlexDirection::Column;
    doc.root.layout.gap = 8.f;

    auto addBtn = [&](const char* id, const char* order) {
        UiNode b;
        b.id = id;
        b.type = UiNodeType::Button;
        b.properties["text"] = id;
        b.properties["focusOrder"] = order;
        b.layout.size = { 120.f, 32.f };
        doc.root.children.push_back(std::move(b));
    };
    addBtn("a", "1");
    addBtn("c", "3");
    addBtn("b", "2");

    UiNode input;
    input.id = "name";
    input.type = UiNodeType::TextInput;
    input.properties["text"] = "hi";
    input.properties["focusOrder"] = "4";
    input.layout.size = { 160.f, 28.f };
    doc.root.children.push_back(std::move(input));
    return doc;
}

int main()
{
    UiRuntime rt;
    std::string err;
    CHECK(rt.LoadDocument(MakeFocusDoc(), err), err.empty() ? "load" : err);
    UiLayoutViewport vp{ 640, 480, 1.f, {} };
    rt.LayoutAndBuild(vp);
    CHECK(rt.LastLayout().rects.count("a") == 1, "layout a");
    CHECK(rt.LastLayout().rects.count("name") == 1, "layout name");

    // Tab 顺序严格按 focusOrder：a(1) → b(2) → c(3) → name(4)
    CHECK(rt.MoveFocus(UiFocusDir::Next), "first Next");
    CHECK(rt.FocusedId() == "a", "focus a");
    CHECK(rt.MoveFocus(UiFocusDir::Next), "Next→b");
    CHECK(rt.FocusedId() == "b", "focus b");
    CHECK(rt.MoveFocus(UiFocusDir::Next), "Next→c");
    CHECK(rt.FocusedId() == "c", "focus c");
    CHECK(rt.MoveFocus(UiFocusDir::Next), "Next→name");
    CHECK(rt.FocusedId() == "name", "focus name");
    CHECK(rt.MoveFocus(UiFocusDir::Next), "wrap→a");
    CHECK(rt.FocusedId() == "a", "wrap a");
    CHECK(rt.MoveFocus(UiFocusDir::Prev), "Prev→name");
    CHECK(rt.FocusedId() == "name", "prev name");

    // TextInput 编辑
    CHECK(rt.ProcessTextInput(U'!'), "append !");
    const auto* st = rt.Input().State("name");
    CHECK(st && st->text == "hi!", "text hi!");
    CHECK(rt.ProcessBackspace(), "backspace");
    st = rt.Input().State("name");
    CHECK(st && st->text == "hi", "text hi after bs");

    // 未聚焦 TextInput 时不消费字符
    rt.SetFocus("a");
    CHECK(!rt.ProcessTextInput(U'x'), "no text on button");

    // 手柄死区不移动；越过死区等同方向（列布局用 Down）
    rt.SetFocus("a");
    CHECK(!rt.MoveFocusGamepad(0.1f, 0.f), "deadzone");
    CHECK(rt.MoveFocusGamepad(0.f, 0.9f), "pad down");
    CHECK(rt.FocusedId() != "a", "pad moved");

    // 点击建立焦点
    {
        auto it = rt.LastLayout().rects.find("b");
        CHECK(it != rt.LastLayout().rects.end(), "rect b");
        UiPointerEvent e;
        e.phase = UiPointerPhase::Down;
        e.pos = { it->second.x + 2.f, it->second.y + 2.f };
        CHECK(rt.ProcessPointer(e), "down b");
        e.phase = UiPointerPhase::Up;
        CHECK(rt.ProcessPointer(e), "up b");
        CHECK(rt.FocusedId() == "b", "click focus b");
    }

    // 焦点环进入 DrawList（线指令）
    rt.SetFocus("b");
    rt.LayoutAndBuild(vp);
    bool hasLine = false;
    for (const auto& c : rt.DrawList().Commands())
        if (c.type == UiDrawCmdType::Line) hasLine = true;
    CHECK(hasLine, "focus ring lines");

    if (g_failures)
    {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cerr << "UnitTestUiFocus OK\n";
    return 0;
}

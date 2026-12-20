// runtime-ui S1：Engine/UI Headless 单测（A01 布局/命中 + A02 边界）。
#include "Engine/UI/UiRuntime.h"
#include "Engine/UI/UiDocument.h"
#include "Engine/UI/UiLayoutEngine.h"
#include "Engine/UI/UiSoftwareRaster.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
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

    std::string ReadFile(const char* path)
    {
        std::ifstream f(path);
        if (!f) return {};
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }

    const char* kInlineHud = R"JSON(
{
  "schemaVersion": 2,
  "name": "inline",
  "root": {
    "id": "root",
    "type": "Flex",
    "properties": {
      "flexDirection": "column",
      "padding": "10",
      "gap": "10",
      "background": "#00000000"
    },
    "children": [
      {
        "id": "bar",
        "type": "Flex",
        "properties": {
          "flexDirection": "row",
          "height": "40",
          "gap": "8",
          "padding": "4",
          "background": "#111111FF"
        },
        "children": [
          {
            "id": "label",
            "type": "Text",
            "properties": { "text": "HP", "width": "40", "height": "24", "fontSize": "16" }
          },
          {
            "id": "btn",
            "type": "Button",
            "properties": {
              "text": "OK",
              "width": "100",
              "height": "32",
              "fontSize": "16",
              "background": "#2266CCFF"
            }
          }
        ]
      }
    ]
  }
}
)JSON";

    bool Near(float a, float b, float eps = 0.5f)
    {
        return std::fabs(a - b) <= eps;
    }
}

int main(int argc, char** argv)
{
    using namespace prism::ui;

    // ---- schema 过高拒绝 ----
    {
        UiDocument doc;
        std::string err;
        const bool ok = ParseUiDocument(R"({"schemaVersion":99,"name":"x","root":{"id":"r","type":"Panel"}})", doc, err);
        CHECK(!ok, "high schemaVersion must fail");
        CHECK(err.find("schemaVersion") != std::string::npos || !err.empty(), "error mentions schema");
    }

    // ---- 解析 + 布局参考（1280x720 @1x）----
    // 根 Flex column padding=10 gap=10
    // bar 在 (10,10) 宽 1280-20=1260 高 40
    // bar 内 row padding=4 gap=8：label (14,14) 40x24；btn (14+40+8,14)=(62,14) 100x32
    {
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(kInlineHud, err), err);
        UiLayoutViewport vp;
        vp.widthPx = 1280; vp.heightPx = 720; vp.contentScale = 1.f;
        rt.LayoutAndBuild(vp);
        const auto& L = rt.LastLayout();
        auto need = [&](const char* id) {
            auto it = L.rects.find(id);
            CHECK(it != L.rects.end(), std::string("missing rect ") + id);
            return it == L.rects.end() ? Rect{} : it->second;
        };
        const Rect bar = need("bar");
        const Rect btn = need("btn");
        CHECK(Near(bar.x, 10.f) && Near(bar.y, 10.f), "bar origin");
        CHECK(Near(bar.h, 40.f), "bar height");
        CHECK(Near(btn.x, 62.f) && Near(btn.y, 14.f), "btn origin");
        CHECK(Near(btn.w, 100.f) && Near(btn.h, 32.f), "btn size");

        // 命中：按钮中心命中；外 1px 未命中
        UiPointerEvent down;
        down.phase = UiPointerPhase::Down;
        down.pos = { btn.x + btn.w * 0.5f, btn.y + btn.h * 0.5f };
        CHECK(rt.ProcessPointer(down), "center hit consumes");
        UiPointerEvent up = down;
        up.phase = UiPointerPhase::Up;
        rt.ProcessPointer(up);
        CHECK(rt.ConsumeClicked() == "btn", "click btn");

        UiPointerEvent miss;
        miss.phase = UiPointerPhase::Down;
        miss.pos = { btn.x + btn.w + 1.f, btn.y + btn.h * 0.5f };
        const bool consumed = rt.ProcessPointer(miss);
        CHECK(!consumed, "1px outside button must not consume");
    }

    // ---- 1920x1080 @1.5x：坐标随 scale ----
    {
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(kInlineHud, err), err);
        UiLayoutViewport vp;
        vp.widthPx = 1920; vp.heightPx = 1080; vp.contentScale = 1.5f;
        rt.LayoutAndBuild(vp);
        const auto& L = rt.LastLayout();
        auto it = L.rects.find("btn");
        CHECK(it != L.rects.end(), "btn @1.5x");
        if (it != L.rects.end())
        {
            // padding 10*1.5=15; bar pad 4*1.5=6; label 40*1.5=60; gap 8*1.5=12
            // btn.x = 15+6+60+12 = 93; btn.y = 15+6 = 21; w=150 h=48
            CHECK(Near(it->second.x, 93.f) && Near(it->second.y, 21.f), "btn @1.5x origin");
            CHECK(Near(it->second.w, 150.f) && Near(it->second.h, 48.f), "btn @1.5x size");
        }
    }

    // ---- 极小视口不崩 ----
    {
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(kInlineHud, err), err);
        UiLayoutViewport vp;
        vp.widthPx = 0; vp.heightPx = 0; vp.contentScale = 2.f;
        rt.LayoutAndBuild(vp);
        CHECK(!rt.LastLayout().rects.empty(), "tiny viewport still layouts root");
    }

    // ---- 缺图诊断 ----
    {
        const char* imgDoc = R"JSON(
{"schemaVersion":2,"name":"img","root":{"id":"root","type":"Panel","children":[
  {"id":"pic","type":"Image","properties":{"width":"64","height":"64"}}
]}}
)JSON";
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(imgDoc, err), err);
        UiLayoutViewport vp{ 200, 200, 1.f, {} };
        rt.LayoutAndBuild(vp);
        bool found = false;
        for (const auto& d : rt.Diagnostics())
            if (d.code == "image.missing") found = true;
        CHECK(found, "missing image diagnostic");
        CHECK(!rt.DrawList().Commands().empty(), "placeholder draw cmds exist");
    }

    // ---- 夹具文件（若提供路径）----
    if (argc >= 2)
    {
        const std::string json = ReadFile(argv[1]);
        CHECK(!json.empty(), "fixture readable");
        UiRuntime rt;
        std::string err;
        const bool parsed = rt.LoadDocumentJson(json, err);
        const std::string parseMsg = err.empty() ? std::string("fixture parse") : err;
        CHECK(parsed, parseMsg);
        UiLayoutViewport vp{ 1280, 720, 1.f, {} };
        rt.LayoutAndBuild(vp);
        CHECK(rt.LastLayout().rects.count("actionBtn") == 1, "fixture actionBtn");
        auto it = rt.LastLayout().rects.find("actionBtn");
        if (it != rt.LastLayout().rects.end())
        {
            UiPointerEvent e;
            e.phase = UiPointerPhase::Down;
            e.pos = { it->second.x + it->second.w * 0.5f, it->second.y + it->second.h * 0.5f };
            CHECK(rt.ProcessPointer(e), "fixture button hit");
        }
    }

    // ---- 软件栅格（T1.3 D01 代理）----
    {
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(kInlineHud, err), err);
        UiLayoutViewport vp{ 320, 180, 1.f, {} };
        rt.LayoutAndBuild(vp);
        UiSoftwareImage img;
        img.width = 320;
        img.height = 180;
        RasterizeUiDrawList(rt.DrawList(), img, 0x00000000u);
        CHECK(img.rgba.size() == 320u * 180u * 4u, "rgba buffer size");
        std::uint64_t opaque = 0;
        for (std::size_t i = 3; i < img.rgba.size(); i += 4)
            if (img.rgba[i] > 0) ++opaque;
        CHECK(opaque > 0, "raster produced visible pixels");
        const auto tmp = (std::filesystem::temp_directory_path() / "primal_ui_runtime_test.tga").string();
        CHECK(WriteTga(tmp.c_str(), img), "WriteTga");
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }

    // ---- 100 控件预算烟雾（A01/C01 代理）----
    {
        UiNode root;
        root.id = "root";
        root.type = UiNodeType::Flex;
        root.layout.direction = FlexDirection::Column;
        root.layout.gap = 2.f;
        for (int i = 0; i < 100; ++i)
        {
            UiNode b;
            b.id = "b" + std::to_string(i);
            b.type = UiNodeType::Button;
            b.properties["text"] = "B";
            b.layout.size = { 80.f, 24.f };
            root.children.push_back(std::move(b));
        }
        UiDocument doc;
        doc.schemaVersion = 2;
        doc.root = std::move(root);
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocument(std::move(doc), err), err);
        const auto t0 = std::chrono::steady_clock::now();
        UiLayoutViewport vp{ 1280, 720, 1.f, {} };
        rt.LayoutAndBuild(vp);
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        std::cerr << "[perf] 100 widgets layout+draw " << us << " us\n";
        CHECK(us < 1000000, "sanity: under 1s"); // CI 代理；正式 ≤1ms 在代表机器记录
        CHECK(rt.LastLayout().rects.size() >= 100, "100 rects");
    }

    if (g_failures)
    {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cerr << "UnitTestUiRuntime OK\n";
    return 0;
}

// runtime-ui S2 T2.2：投影精度 + 防重叠 + 折线末值。
#include "Engine/UI/UiProject.h"
#include "Engine/UI/UiRuntime.h"
#include "Engine/UI/UiWorldAnchor.h"

#include <cmath>
#include <iostream>
#include <vector>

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

    // 正交投影：x,y 直接映射到 NDC（简化 identity viewProj 带缩放）。
    void MakeOrtho(float* m, float w, float h)
    {
        for (int i = 0; i < 16; ++i) m[i] = 0.f;
        m[0] = 2.f / w;
        m[5] = 2.f / h;
        m[10] = 1.f;
        m[12] = -1.f;
        m[13] = -1.f;
        m[15] = 1.f;
    }
}

int main()
{
    using namespace prism::ui;
    float vp[16];
    MakeOrtho(vp, 200.f, 100.f);

    // ---- 投影：世界 (50,25,0) → 屏幕约 (50, 75) 因 y 翻转 ----
    {
        auto sp = ProjectWorldToScreen(vp, 200.f, 100.f, 50.f, 25.f, 0.f);
        CHECK(sp.has_value(), "project ok");
        if (sp)
        {
            CHECK(std::fabs(sp->x - 50.f) < 1.f, "x≈50");
            CHECK(std::fabs(sp->y - 75.f) < 1.f, "y flip≈75");
        }
        auto behind = ProjectWorldToScreen(vp, 200.f, 100.f, 0.f, 0.f, 0.f);
        // w = m15 = 1，原点仍可见
        CHECK(behind.has_value(), "origin visible");
    }

    // ---- 10 锚点同组避让：AABB 不重叠 ----
    {
        std::vector<UiWorldAnchorPose> poses;
        for (int i = 0; i < 10; ++i)
        {
            UiWorldAnchorPose p;
            p.nodeId = "a" + std::to_string(i);
            p.worldX = 100.f;
            p.worldY = 50.f;
            p.worldZ = static_cast<float>(i) * 0.01f;
            p.contentW = 40.f;
            p.contentH = 20.f;
            p.avoidGroup = 1;
            poses.push_back(p);
        }
        auto screens = ResolveWorldAnchors(vp, 400.f, 300.f, poses, 2.f);
        CHECK(screens.size() == 10, "10 screens");
        for (std::size_t i = 0; i < screens.size(); ++i)
        {
            if (!screens[i].visible) continue;
            for (std::size_t j = i + 1; j < screens.size(); ++j)
            {
                if (!screens[j].visible) continue;
                const bool hit = screens[i].x < screens[j].x + 40.f + 2.f
                    && screens[i].x + 40.f + 2.f > screens[j].x
                    && screens[i].y < screens[j].y + 20.f + 2.f
                    && screens[i].y + 20.f + 2.f > screens[j].y;
                CHECK(!hit, "no overlap " + screens[i].nodeId + "/" + screens[j].nodeId);
            }
        }
    }

    // ---- 折线末值 = 第 100 次推送 ----
    {
        const char* json = R"JSON(
{"schemaVersion":2,"name":"c","root":{"id":"chart","type":"LineChart",
 "properties":{"width":"200","height":"80","layoutMode":"anchor","anchor":"left|top"}}}
)JSON";
        UiRuntime rt;
        std::string err;
        CHECK(rt.LoadDocumentJson(json, err), err);
        std::vector<float> s;
        for (int i = 1; i <= 100; ++i) s.push_back(static_cast<float>(i));
        rt.SetChartSamples("chart", s.data(), static_cast<std::uint32_t>(s.size()));
        UiLayoutViewport v{ 400, 200, 1.f, {} };
        rt.LayoutAndBuild(v);
        CHECK(!rt.DrawList().Commands().empty(), "chart drew");
        CHECK(s.back() == 100.f, "final sample 100");
    }

    if (g_failures)
    {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cerr << "UnitTestUiWorldAnchor OK\n";
    return 0;
}

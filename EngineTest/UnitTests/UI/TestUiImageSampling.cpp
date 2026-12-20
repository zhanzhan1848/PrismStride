// runtime-ui：Image / NineSlice 切图采样（跨平台 Headless）。
// 用 RegisterRgba 避免依赖系统字体/外部素材；另用临时 PNG 验证 LoadOrGet。
#include "Engine/UI/UiDrawList.h"
#include "Engine/UI/UiImageStore.h"
#include "Engine/UI/UiRuntime.h"
#include "Engine/UI/UiSoftwareRaster.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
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

    std::uint32_t PixelAt(const prism::ui::UiSoftwareImage& img, int x, int y)
    {
        if (x < 0 || y < 0 || x >= img.width || y >= img.height) return 0;
        const std::size_t i = (static_cast<std::size_t>(y) * static_cast<std::size_t>(img.width)
                               + static_cast<std::size_t>(x)) * 4u;
        return static_cast<std::uint32_t>(img.rgba[i + 0])
             | (static_cast<std::uint32_t>(img.rgba[i + 1]) << 8)
             | (static_cast<std::uint32_t>(img.rgba[i + 2]) << 16)
             | (static_cast<std::uint32_t>(img.rgba[i + 3]) << 24);
    }

    // 8x8 棋盘：四角红/绿/蓝/黄，中心品红，边条青色——验证 9-slice 角不拉伸采样点。
    void MakeSliceSource(std::vector<std::uint8_t>& out, int w, int h)
    {
        out.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u, 0);
        auto put = [&](int x, int y, std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t a = 255) {
            const std::size_t i = (static_cast<std::size_t>(y) * static_cast<std::size_t>(w)
                                   + static_cast<std::size_t>(x)) * 4u;
            out[i + 0] = r; out[i + 1] = g; out[i + 2] = b; out[i + 3] = a;
        };
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
            {
                const bool left = x < 2;
                const bool right = x >= w - 2;
                const bool top = y < 2;
                const bool bottom = y >= h - 2;
                if (top && left) put(x, y, 255, 0, 0);
                else if (top && right) put(x, y, 0, 255, 0);
                else if (bottom && left) put(x, y, 0, 0, 255);
                else if (bottom && right) put(x, y, 255, 255, 0);
                else if (top || bottom || left || right) put(x, y, 0, 255, 255);
                else put(x, y, 255, 0, 255);
            }
    }
}

int main()
{
    using namespace prism::ui;
    namespace fs = std::filesystem;

    // ---- 1) RegisterRgba + 整图采样 ----
    {
        UiImageStore store;
        std::vector<std::uint8_t> px;
        MakeSliceSource(px, 8, 8);
        const int slot = store.RegisterRgba("slice8", 8, 8, px.data());
        CHECK(slot >= 0, "RegisterRgba");
        CHECK(store.Width(slot) == 8 && store.Height(slot) == 8, "dims");

        UiDrawList list;
        list.AddImage(Rect{ 0.f, 0.f, 8.f, 8.f }, slot, 0.f, 0.f, 1.f, 1.f,
                      ColorRGBA{ 1.f, 1.f, 1.f, 1.f }, "img");
        UiSoftwareImage img;
        img.width = 8;
        img.height = 8;
        RasterizeUiDrawList(list, img, 0x00000000u, nullptr, &store);
        // Pack = R | G<<8 | B<<16 | A<<24
        CHECK(PixelAt(img, 0, 0) == 0xFF0000FFu, "TL red");
        CHECK(PixelAt(img, 7, 0) == 0xFF00FF00u, "TR green");
        CHECK(PixelAt(img, 0, 7) == 0xFFFF0000u, "BL blue");
        CHECK(PixelAt(img, 7, 7) == 0xFF00FFFFu, "BR yellow");
        CHECK(PixelAt(img, 3, 3) == 0xFFFF00FFu, "center magenta");
    }

    // ---- 2) NineSlice：放大后四角颜色保持（不采样中心）----
    {
        UiImageStore store;
        std::vector<std::uint8_t> px;
        MakeSliceSource(px, 8, 8);
        const int slot = store.RegisterRgba("slice8b", 8, 8, px.data());
        UiDrawList list;
        // border=2 源像素；dest 32x32 @ scale=1 → 角区 2px，中心拉伸
        list.AddNineSlice(Rect{ 0.f, 0.f, 32.f, 32.f }, slot, 8, 8,
                          2.f, 2.f, 2.f, 2.f, 1.f,
                          ColorRGBA{ 1.f, 1.f, 1.f, 1.f }, "nine");
        CHECK(list.Commands().size() == 9u, "nine patches");
        UiSoftwareImage img;
        img.width = 32;
        img.height = 32;
        RasterizeUiDrawList(list, img, 0x00000000u, nullptr, &store);
        CHECK((PixelAt(img, 0, 0) & 0x00FFFFFFu) == 0x000000FFu, "nine TL red");
        CHECK((PixelAt(img, 31, 0) & 0x00FFFFFFu) == 0x0000FF00u, "nine TR green");
        CHECK((PixelAt(img, 0, 31) & 0x00FFFFFFu) == 0x00FF0000u, "nine BL blue");
        CHECK((PixelAt(img, 31, 31) & 0x00FFFFFFu) == 0x0000FFFFu, "nine BR yellow");
        CHECK((PixelAt(img, 16, 16) & 0x00FFFFFFu) == 0x00FF00FFu, "nine center magenta");
    }

    // ---- 3) 缺图：诊断 + 占位，不崩溃 ----
    {
        UiRuntime rt;
        std::string err;
        const char* json = R"JSON(
{"schemaVersion":2,"name":"miss","root":{"id":"root","type":"Panel","children":[
  {"id":"pic","type":"Image","properties":{"image":"__no_such_ui_tex__.png","width":"40","height":"40"}}
]}}
)JSON";
        CHECK(rt.LoadDocumentJson(json, err), std::string("load: ") + err);
        UiLayoutViewport vp;
        vp.widthPx = 128.f;
        vp.heightPx = 128.f;
        vp.contentScale = 1.f;
        rt.LayoutAndBuild(vp);
        bool saw = false;
        for (const auto& d : rt.Diagnostics())
            if (d.code == "image.load_failed") saw = true;
        CHECK(saw, "expect image.load_failed diagnostic");
        UiSoftwareImage img;
        img.width = 128;
        img.height = 128;
        RasterizeUiDrawList(rt.DrawList(), img, 0x00000000u, &rt.Fonts(), &rt.Images());
        CHECK(!img.rgba.empty(), "raster ok after missing image");
    }

    // ---- 4) 临时 PNG + LoadOrGet + Runtime Image 节点 ----
    {
        std::error_code ec;
        const fs::path dir = fs::temp_directory_path(ec) / "primal_ui_image_sample";
        fs::create_directories(dir, ec);
        const fs::path pngPath = dir / "solid_red.png";

        // 写 4x4 纯红 PNG（经软件栅格 + WritePng，跨平台）
        {
            UiSoftwareImage red;
            red.width = 4;
            red.height = 4;
            red.rgba.assign(4u * 4u * 4u, 0);
            for (std::size_t i = 0; i < red.rgba.size(); i += 4)
            {
                red.rgba[i + 0] = 200;
                red.rgba[i + 1] = 10;
                red.rgba[i + 2] = 10;
                red.rgba[i + 3] = 255;
            }
            CHECK(WritePng(pngPath.string().c_str(), red), "WritePng fixture");
        }

        UiImageStore store;
        store.AddSearchRoot(dir.string());
        const int slot = store.LoadOrGet("solid_red.png");
        CHECK(slot >= 0, "LoadOrGet relative via search root");
        CHECK(store.LoadOrGet(pngPath.string().c_str()) == slot, "absolute resolves same slot");

        UiRuntime rt;
        rt.AddImageSearchRoot(dir.string());
        std::string err;
        const std::string json =
            std::string("{\"schemaVersion\":2,\"name\":\"ok\",\"root\":{\"id\":\"root\",\"type\":\"Panel\",\"children\":[")
            + "{\"id\":\"pic\",\"type\":\"Image\",\"properties\":{"
            + "\"image\":\"solid_red.png\",\"width\":\"16\",\"height\":\"16\",\"tint\":\"#FFFFFFFF\""
            + "}}]}}";
        CHECK(rt.LoadDocumentJson(json, err), std::string("runtime load: ") + err);
        UiLayoutViewport vp;
        vp.widthPx = 64.f;
        vp.heightPx = 64.f;
        vp.contentScale = 1.f;
        rt.LayoutAndBuild(vp);
        bool failed = false;
        for (const auto& d : rt.Diagnostics())
            if (d.code == "image.load_failed" || d.code == "image.missing") failed = true;
        CHECK(!failed, "no image failure diagnostics");

        bool hasImageCmd = false;
        for (const auto& c : rt.DrawList().Commands())
            if (c.type == UiDrawCmdType::Image && c.texturePage >= 0) hasImageCmd = true;
        CHECK(hasImageCmd, "draw list contains Image cmd");

        UiSoftwareImage img;
        img.width = 64;
        img.height = 64;
        RasterizeUiDrawList(rt.DrawList(), img, 0x00000000u, &rt.Fonts(), &rt.Images());
        // 命中 pic 中心附近像素应偏红
        const auto& rects = rt.LastLayout().rects;
        const auto it = rects.find("pic");
        CHECK(it != rects.end(), "pic layout rect");
        if (it != rects.end())
        {
            const int cx = static_cast<int>(it->second.x + it->second.w * 0.5f);
            const int cy = static_cast<int>(it->second.y + it->second.h * 0.5f);
            const std::uint32_t p = PixelAt(img, cx, cy);
            const std::uint32_t r = p & 0xFFu;
            CHECK(r >= 150u, "sampled center is reddish");
        }

        fs::remove_all(dir, ec);
    }

    // ---- 5) tint 乘法 ----
    {
        UiImageStore store;
        std::vector<std::uint8_t> white(4 * 4 * 4, 255);
        const int slot = store.RegisterRgba("white", 4, 4, white.data());
        UiDrawList list;
        list.AddImage(Rect{ 0.f, 0.f, 4.f, 4.f }, slot, 0.f, 0.f, 1.f, 1.f,
                      ColorRGBA{ 0.5f, 0.f, 0.f, 1.f }, "t");
        UiSoftwareImage img;
        img.width = 4;
        img.height = 4;
        RasterizeUiDrawList(list, img, 0x00000000u, nullptr, &store);
        const std::uint32_t p = PixelAt(img, 1, 1);
        CHECK((p & 0xFFu) >= 120u && (p & 0xFFu) <= 140u, "tint R ~128");
        CHECK(((p >> 8) & 0xFFu) == 0u, "tint G 0");
    }

    if (g_failures)
    {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "TestUiImageSampling: OK\n";
    return 0;
}

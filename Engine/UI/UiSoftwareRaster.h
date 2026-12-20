#pragma once
// Headless / CI 用：把 UiDrawList 的 Rect/Line/Glyph/Image 命令栅格化到 RGBA8（无 GPU）。
// 用于 S1-D01 代理取证与布局可视化；Image/NineSlice 采样 UiImageStore。
#include "UiDrawList.h"
#include <cstdint>
#include <vector>

namespace prism::ui
{
    class UiFontAtlas;
    class UiImageStore;

    struct UiSoftwareImage
    {
        int width = 0;
        int height = 0;
        std::vector<std::uint8_t> rgba; // row-major RGBA8
    };

    /// 将 draw list 栅格化到 image（先 Clear 为 clearRgba）。
    /// fonts：TextGlyph 采样字形图集；images：Image/NineSlice 采样外部贴图。
    void RasterizeUiDrawList(const UiDrawList& list, UiSoftwareImage& image,
                             std::uint32_t clearRgba = 0x00000000u,
                             const UiFontAtlas* fonts = nullptr,
                             const UiImageStore* images = nullptr);

    /// 写出未压缩 TGA（BGRA 翻转），失败返回 false。
    bool WriteTga(const char* path, const UiSoftwareImage& image);

    /// 写出 PNG（RGBA8），失败返回 false。供 Player/CI 与 editor.diff 对账。
    bool WritePng(const char* path, const UiSoftwareImage& image);
}

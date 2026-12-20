#include "UiSoftwareRaster.h"
#include "UiFontAtlas.h"
#include "UiImageStore.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

// 与 LightmapPagePng 同：STATIC 隔离，避免与 EngineTest 内多份 stb 实现冲突。
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace prism::ui
{
    namespace
    {
        void PutPixel(UiSoftwareImage& image, int x, int y, std::uint32_t rgba)
        {
            if (x < 0 || y < 0 || x >= image.width || y >= image.height) return;
            const std::size_t i = (static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width)
                                   + static_cast<std::size_t>(x)) * 4u;
            const float srcA = static_cast<float>((rgba >> 24) & 0xFFu) / 255.f;
            if (srcA <= 0.f) return;
            if (srcA >= 0.999f)
            {
                image.rgba[i + 0] = static_cast<std::uint8_t>(rgba & 0xFFu);
                image.rgba[i + 1] = static_cast<std::uint8_t>((rgba >> 8) & 0xFFu);
                image.rgba[i + 2] = static_cast<std::uint8_t>((rgba >> 16) & 0xFFu);
                image.rgba[i + 3] = static_cast<std::uint8_t>((rgba >> 24) & 0xFFu);
                return;
            }
            const float dstA = static_cast<float>(image.rgba[i + 3]) / 255.f;
            const float outA = srcA + dstA * (1.f - srcA);
            auto mix = [&](std::uint8_t dst, std::uint8_t src) -> std::uint8_t {
                const float s = static_cast<float>(src) / 255.f;
                const float d = static_cast<float>(dst) / 255.f;
                const float o = (s * srcA + d * dstA * (1.f - srcA)) / (outA > 1e-6f ? outA : 1.f);
                return static_cast<std::uint8_t>(std::clamp(o, 0.f, 1.f) * 255.f + 0.5f);
            };
            image.rgba[i + 0] = mix(image.rgba[i + 0], static_cast<std::uint8_t>(rgba & 0xFFu));
            image.rgba[i + 1] = mix(image.rgba[i + 1], static_cast<std::uint8_t>((rgba >> 8) & 0xFFu));
            image.rgba[i + 2] = mix(image.rgba[i + 2], static_cast<std::uint8_t>((rgba >> 16) & 0xFFu));
            image.rgba[i + 3] = static_cast<std::uint8_t>(std::clamp(outA, 0.f, 1.f) * 255.f + 0.5f);
        }

        void FillRect(UiSoftwareImage& image, int x0, int y0, int x1, int y1, std::uint32_t rgba,
                      const Rect* clip)
        {
            if (clip)
            {
                x0 = std::max(x0, static_cast<int>(clip->x));
                y0 = std::max(y0, static_cast<int>(clip->y));
                x1 = std::min(x1, static_cast<int>(clip->Right()));
                y1 = std::min(y1, static_cast<int>(clip->Bottom()));
            }
            x0 = std::max(0, x0);
            y0 = std::max(0, y0);
            x1 = std::min(image.width, x1);
            y1 = std::min(image.height, y1);
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                    PutPixel(image, x, y, rgba);
        }
        void FillGlyphQuad(UiSoftwareImage& image,
                           float x0, float y0, float x1, float y1,
                           float u0, float v0, float u1, float v1,
                           std::uint32_t rgba, const Rect* clip,
                           const std::uint8_t* pagePixels, int pageSize)
        {
            if (!pagePixels || pageSize <= 0) return;
            const float qw = x1 - x0;
            const float qh = y1 - y0;
            if (qw <= 0.f || qh <= 0.f) return;

            int ix0 = static_cast<int>(x0);
            int iy0 = static_cast<int>(y0);
            int ix1 = static_cast<int>(x1 + 0.5f);
            int iy1 = static_cast<int>(y1 + 0.5f);
            if (clip)
            {
                ix0 = std::max(ix0, static_cast<int>(clip->x));
                iy0 = std::max(iy0, static_cast<int>(clip->y));
                ix1 = std::min(ix1, static_cast<int>(clip->Right()));
                iy1 = std::min(iy1, static_cast<int>(clip->Bottom()));
            }
            ix0 = std::max(0, ix0);
            iy0 = std::max(0, iy0);
            ix1 = std::min(image.width, ix1);
            iy1 = std::min(image.height, iy1);

            const std::uint32_t rgb = rgba & 0x00FFFFFFu;
            const std::uint32_t baseA = (rgba >> 24) & 0xFFu;
            if (baseA == 0) return;

            for (int y = iy0; y < iy1; ++y)
            {
                const float ty = (static_cast<float>(y) + 0.5f - y0) / qh;
                const float v = v0 + (v1 - v0) * std::clamp(ty, 0.f, 1.f);
                const int py = std::clamp(static_cast<int>(v * static_cast<float>(pageSize)), 0, pageSize - 1);
                const std::uint8_t* row = pagePixels + static_cast<std::size_t>(py) * static_cast<std::size_t>(pageSize);
                for (int x = ix0; x < ix1; ++x)
                {
                    const float tx = (static_cast<float>(x) + 0.5f - x0) / qw;
                    const float u = u0 + (u1 - u0) * std::clamp(tx, 0.f, 1.f);
                    const int px = std::clamp(static_cast<int>(u * static_cast<float>(pageSize)), 0, pageSize - 1);
                    const std::uint32_t glyphA = row[px];
                    if (glyphA == 0) continue;
                    const std::uint32_t outA = (baseA * glyphA + 127u) / 255u;
                    if (outA == 0) continue;
                    PutPixel(image, x, y, rgb | (outA << 24));
                }
            }
        }

        void FillImageQuad(UiSoftwareImage& image,
                           float x0, float y0, float x1, float y1,
                           float u0, float v0, float u1, float v1,
                           std::uint32_t tintRgba, const Rect* clip,
                           const std::uint8_t* texPixels, int texW, int texH)
        {
            if (!texPixels || texW <= 0 || texH <= 0) return;
            const float qw = x1 - x0;
            const float qh = y1 - y0;
            if (qw <= 0.f || qh <= 0.f) return;

            int ix0 = static_cast<int>(x0);
            int iy0 = static_cast<int>(y0);
            int ix1 = static_cast<int>(x1 + 0.5f);
            int iy1 = static_cast<int>(y1 + 0.5f);
            if (clip)
            {
                ix0 = std::max(ix0, static_cast<int>(clip->x));
                iy0 = std::max(iy0, static_cast<int>(clip->y));
                ix1 = std::min(ix1, static_cast<int>(clip->Right()));
                iy1 = std::min(iy1, static_cast<int>(clip->Bottom()));
            }
            ix0 = std::max(0, ix0);
            iy0 = std::max(0, iy0);
            ix1 = std::min(image.width, ix1);
            iy1 = std::min(image.height, iy1);

            const float tintR = static_cast<float>((tintRgba >> 0) & 0xFFu) / 255.f;
            const float tintG = static_cast<float>((tintRgba >> 8) & 0xFFu) / 255.f;
            const float tintB = static_cast<float>((tintRgba >> 16) & 0xFFu) / 255.f;
            const float tintA = static_cast<float>((tintRgba >> 24) & 0xFFu) / 255.f;
            if (tintA <= 0.f) return;

            for (int y = iy0; y < iy1; ++y)
            {
                const float ty = (static_cast<float>(y) + 0.5f - y0) / qh;
                const float v = v0 + (v1 - v0) * std::clamp(ty, 0.f, 1.f);
                // 最近邻：跨平台像素确定性（CI 对账）；避免双线性浮点漂移。
                const int py = std::clamp(static_cast<int>(v * static_cast<float>(texH)), 0, texH - 1);
                const std::uint8_t* row = texPixels
                    + static_cast<std::size_t>(py) * static_cast<std::size_t>(texW) * 4u;
                for (int x = ix0; x < ix1; ++x)
                {
                    const float tx = (static_cast<float>(x) + 0.5f - x0) / qw;
                    const float u = u0 + (u1 - u0) * std::clamp(tx, 0.f, 1.f);
                    const int px = std::clamp(static_cast<int>(u * static_cast<float>(texW)), 0, texW - 1);
                    const std::uint8_t* p = row + static_cast<std::size_t>(px) * 4u;
                    const float sr = (static_cast<float>(p[0]) / 255.f) * tintR;
                    const float sg = (static_cast<float>(p[1]) / 255.f) * tintG;
                    const float sb = (static_cast<float>(p[2]) / 255.f) * tintB;
                    const float sa = (static_cast<float>(p[3]) / 255.f) * tintA;
                    if (sa <= 0.f) continue;
                    const auto q8 = [](float c) -> std::uint32_t {
                        return static_cast<std::uint32_t>(std::clamp(c, 0.f, 1.f) * 255.f + 0.5f);
                    };
                    PutPixel(image, x, y,
                             q8(sr) | (q8(sg) << 8) | (q8(sb) << 16) | (q8(sa) << 24));
                }
            }
        }
    }

    void RasterizeUiDrawList(const UiDrawList& list, UiSoftwareImage& image,
                             std::uint32_t clearRgba, const UiFontAtlas* fonts,
                             const UiImageStore* images)
    {
        if (image.width <= 0 || image.height <= 0) return;
        const std::size_t n = static_cast<std::size_t>(image.width) * static_cast<std::size_t>(image.height) * 4u;
        image.rgba.assign(n, 0);
        const std::uint8_t cr = static_cast<std::uint8_t>(clearRgba & 0xFFu);
        const std::uint8_t cg = static_cast<std::uint8_t>((clearRgba >> 8) & 0xFFu);
        const std::uint8_t cb = static_cast<std::uint8_t>((clearRgba >> 16) & 0xFFu);
        const std::uint8_t ca = static_cast<std::uint8_t>((clearRgba >> 24) & 0xFFu);
        for (std::size_t i = 0; i < n; i += 4)
        {
            image.rgba[i + 0] = cr;
            image.rgba[i + 1] = cg;
            image.rgba[i + 2] = cb;
            image.rgba[i + 3] = ca;
        }

        const auto& vtx = list.Vertices();
        const auto& idx = list.Indices();
        for (const auto& cmd : list.Commands())
        {
            if (cmd.type != UiDrawCmdType::Rect && cmd.type != UiDrawCmdType::Line
                && cmd.type != UiDrawCmdType::Image && cmd.type != UiDrawCmdType::NineSlice
                && cmd.type != UiDrawCmdType::TextGlyph)
                continue;
            if (cmd.idxCount < 6 || cmd.idxOffset + 6 > idx.size()) continue;
            // 每个命令一个四边形：取前两个三角形对角顶点包围盒。
            const auto i0 = idx[cmd.idxOffset + 0];
            const auto i2 = idx[cmd.idxOffset + 2];
            if (i0 >= vtx.size() || i2 >= vtx.size()) continue;
            const float x0 = std::min(vtx[i0].x, vtx[i2].x);
            const float y0 = std::min(vtx[i0].y, vtx[i2].y);
            const float x1 = std::max(vtx[i0].x, vtx[i2].x);
            const float y1 = std::max(vtx[i0].y, vtx[i2].y);
            const Rect* clip = (cmd.clip.w > 0.f && cmd.clip.h > 0.f) ? &cmd.clip : nullptr;
            std::uint32_t rgba = cmd.rgba;
            if (cmd.type == UiDrawCmdType::TextGlyph)
            {
                if (((rgba >> 24) & 0xFFu) == 0) rgba = 0xFFFFFFFFu;
                if (fonts)
                {
                    if (const std::uint8_t* pagePixels = fonts->PagePixels(cmd.texturePage))
                    {
                        FillGlyphQuad(image, x0, y0, x1, y1,
                                      vtx[i0].u, vtx[i0].v, vtx[i2].u, vtx[i2].v,
                                      rgba, clip, pagePixels, UiFontAtlas::kPageSize);
                        continue;
                    }
                }
            }
            else if ((cmd.type == UiDrawCmdType::Image || cmd.type == UiDrawCmdType::NineSlice)
                     && images && cmd.texturePage >= 0)
            {
                if (const std::uint8_t* tex = images->Pixels(cmd.texturePage))
                {
                    FillImageQuad(image, x0, y0, x1, y1,
                                  vtx[i0].u, vtx[i0].v, vtx[i2].u, vtx[i2].v,
                                  rgba, clip, tex,
                                  images->Width(cmd.texturePage), images->Height(cmd.texturePage));
                    continue;
                }
            }
            FillRect(image,
                     static_cast<int>(x0), static_cast<int>(y0),
                     static_cast<int>(x1 + 0.5f), static_cast<int>(y1 + 0.5f),
                     rgba, clip);
        }
    }

    bool WriteTga(const char* path, const UiSoftwareImage& image)
    {
        if (!path || image.width <= 0 || image.height <= 0
            || image.rgba.size() < static_cast<std::size_t>(image.width) * static_cast<std::size_t>(image.height) * 4u)
            return false;
        FILE* f = std::fopen(path, "wb");
        if (!f) return false;
        unsigned char header[18]{};
        header[2] = 2; // uncompressed true-color
        header[12] = static_cast<unsigned char>(image.width & 0xFF);
        header[13] = static_cast<unsigned char>((image.width >> 8) & 0xFF);
        header[14] = static_cast<unsigned char>(image.height & 0xFF);
        header[15] = static_cast<unsigned char>((image.height >> 8) & 0xFF);
        header[16] = 32;
        header[17] = 0x20; // top-left origin
        if (std::fwrite(header, 1, 18, f) != 18)
        {
            std::fclose(f);
            return false;
        }
        // TGA expects BGRA.
        std::vector<unsigned char> row(static_cast<std::size_t>(image.width) * 4u);
        for (int y = 0; y < image.height; ++y)
        {
            const std::uint8_t* src = image.rgba.data()
                + static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width) * 4u;
            for (int x = 0; x < image.width; ++x)
            {
                row[static_cast<std::size_t>(x) * 4u + 0] = src[static_cast<std::size_t>(x) * 4u + 2];
                row[static_cast<std::size_t>(x) * 4u + 1] = src[static_cast<std::size_t>(x) * 4u + 1];
                row[static_cast<std::size_t>(x) * 4u + 2] = src[static_cast<std::size_t>(x) * 4u + 0];
                row[static_cast<std::size_t>(x) * 4u + 3] = src[static_cast<std::size_t>(x) * 4u + 3];
            }
            if (std::fwrite(row.data(), 1, row.size(), f) != row.size())
            {
                std::fclose(f);
                return false;
            }
        }
        std::fclose(f);
        return true;
    }

    bool WritePng(const char* path, const UiSoftwareImage& image)
    {
        if (!path || image.width <= 0 || image.height <= 0
            || image.rgba.size() < static_cast<std::size_t>(image.width) * static_cast<std::size_t>(image.height) * 4u)
            return false;
        const int stride = image.width * 4;
        return stbi_write_png(path, image.width, image.height, 4, image.rgba.data(), stride) != 0;
    }
}

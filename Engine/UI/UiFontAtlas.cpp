#include "UiFontAtlas.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <new>

#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#include <stb_truetype.h>

namespace prism::ui
{
    namespace
    {
        void FillBuiltinGlyph(char32_t cp, int px, std::vector<std::uint8_t>& rgba, int& w, int& h)
        {
            // 方框占位或简易笔画
            w = std::max(4, px * 3 / 5);
            h = std::max(6, px);
            rgba.assign(static_cast<size_t>(w * h), 0);
            if (cp == U' ' || cp == 0)
            {
                w = std::max(2, px / 3);
                rgba.assign(static_cast<size_t>(w * h), 0);
                return;
            }
            // 画边框 + 中间一竖（可区分缺字与普通字）
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                {
                    const bool edge = x == 0 || y == 0 || x == w - 1 || y == h - 1;
                    const bool mid = (cp >= 33 && cp < 127) && (x == w / 2) && y > 1 && y < h - 2;
                    rgba[static_cast<size_t>(y * w + x)] = (edge || mid) ? 255 : 0;
                }
        }
    }

    UiFontAtlas::UiFontAtlas()
    {
        pages_.emplace_back(static_cast<size_t>(kPageSize * kPageSize), 0);
    }

    UiFontAtlas::~UiFontAtlas()
    {
        if (stb_fontinfo_)
        {
            delete static_cast<stbtt_fontinfo*>(stb_fontinfo_);
            stb_fontinfo_ = nullptr;
        }
    }

    bool UiFontAtlas::LoadFromMemory(const std::uint8_t* data, int size, std::string& error)
    {
        error.clear();
        if (!data || size <= 0)
        {
            error = "empty font buffer";
            return false;
        }
        ttf_copy_.assign(data, data + size);
        auto* info = new (std::nothrow) stbtt_fontinfo();
        if (!info)
        {
            error = "oom";
            return false;
        }
        if (!stbtt_InitFont(info, ttf_copy_.data(), stbtt_GetFontOffsetForIndex(ttf_copy_.data(), 0)))
        {
            delete info;
            error = "stbtt_InitFont failed";
            ttf_copy_.clear();
            return false;
        }
        if (stb_fontinfo_)
            delete static_cast<stbtt_fontinfo*>(stb_fontinfo_);
        stb_fontinfo_ = info;
        cache_.clear();
        pages_.clear();
        pages_.emplace_back(static_cast<size_t>(kPageSize * kPageSize), 0);
        pack_x_ = pack_y_ = 1;
        pack_row_h_ = 0;
        return true;
    }

    bool UiFontAtlas::LoadFromFile(const char* path, std::string& error)
    {
        error.clear();
        if (!path || !*path)
        {
            error = "empty font path";
            return false;
        }
        std::ifstream f(path, std::ios::binary);
        if (!f)
        {
            error = std::string("cannot open font: ") + path;
            return false;
        }
        f.seekg(0, std::ios::end);
        const std::streamoff len = f.tellg();
        if (len <= 0)
        {
            error = "font file empty";
            return false;
        }
        f.seekg(0, std::ios::beg);
        std::vector<std::uint8_t> buf(static_cast<size_t>(len));
        f.read(reinterpret_cast<char*>(buf.data()), len);
        return LoadFromMemory(buf.data(), static_cast<int>(buf.size()), error);
    }

    bool UiFontAtlas::LoadSystemDefaultFont()
    {
        if (HasTrueType()) return true;
        static const char* kCandidates[] = {
#if defined(__APPLE__)
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
#elif defined(_WIN32)
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
#else
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
#endif
        };
        std::string err;
        for (const char* p : kCandidates)
        {
            if (LoadFromFile(p, err)) return true;
        }
        return false;
    }

    bool UiFontAtlas::DecodeUtf8(std::string_view utf8, size_t& i, char32_t& cp)
    {
        if (i >= utf8.size()) return false;
        const auto c0 = static_cast<unsigned char>(utf8[i++]);
        if (c0 < 0x80) { cp = c0; return true; }
        if ((c0 & 0xE0) == 0xC0 && i < utf8.size())
        {
            const auto c1 = static_cast<unsigned char>(utf8[i++]);
            cp = ((c0 & 0x1F) << 6) | (c1 & 0x3F);
            return true;
        }
        if ((c0 & 0xF0) == 0xE0 && i + 1 < utf8.size())
        {
            const auto c1 = static_cast<unsigned char>(utf8[i++]);
            const auto c2 = static_cast<unsigned char>(utf8[i++]);
            cp = ((c0 & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
            return true;
        }
        if ((c0 & 0xF8) == 0xF0 && i + 2 < utf8.size())
        {
            const auto c1 = static_cast<unsigned char>(utf8[i++]);
            const auto c2 = static_cast<unsigned char>(utf8[i++]);
            const auto c3 = static_cast<unsigned char>(utf8[i++]);
            cp = ((c0 & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
            return true;
        }
        cp = 0xFFFD;
        return true;
    }

    UiFontAtlas::GlyphEntry UiFontAtlas::BakePlaceholder(char32_t cp, int px) const
    {
        GlyphEntry e = BakeBuiltin(cp, px);
        e.placeholder = true;
        return e;
    }

    UiFontAtlas::GlyphEntry UiFontAtlas::BakeBuiltin(char32_t cp, int px) const
    {
        std::vector<std::uint8_t> bitmap;
        int gw = 0, gh = 0;
        FillBuiltinGlyph(cp, px, bitmap, gw, gh);
        GlyphEntry e;
        e.w = gw; e.h = gh;
        e.advance = static_cast<float>(gw + 1);
        e.xoff = 0.f;
        e.yoff = -static_cast<float>(gh);
        // pack
        if (pack_x_ + gw + 1 >= kPageSize)
        {
            pack_x_ = 1;
            pack_y_ += pack_row_h_ + 1;
            pack_row_h_ = 0;
        }
        if (pack_y_ + gh + 1 >= kPageSize)
        {
            pages_.emplace_back(static_cast<size_t>(kPageSize * kPageSize), 0);
            pack_x_ = pack_y_ = 1;
            pack_row_h_ = 0;
        }
        e.page = static_cast<int>(pages_.size()) - 1;
        e.x = pack_x_;
        e.y = pack_y_;
        auto& page = pages_[static_cast<size_t>(e.page)];
        for (int y = 0; y < gh; ++y)
            for (int x = 0; x < gw; ++x)
                page[static_cast<size_t>((e.y + y) * kPageSize + (e.x + x))] = bitmap[static_cast<size_t>(y * gw + x)];
        pack_x_ += gw + 1;
        pack_row_h_ = std::max(pack_row_h_, gh);
        return e;
    }

    UiFontAtlas::GlyphEntry UiFontAtlas::BakeStb(char32_t cp, int px) const
    {
        auto* info = static_cast<stbtt_fontinfo*>(stb_fontinfo_);
        const float scale = stbtt_ScaleForPixelHeight(info, static_cast<float>(px));
        int advance = 0, lsb = 0;
        stbtt_GetCodepointHMetrics(info, static_cast<int>(cp), &advance, &lsb);
        int x0, y0, x1, y1;
        stbtt_GetCodepointBitmapBox(info, static_cast<int>(cp), scale, scale, &x0, &y0, &x1, &y1);
        const int gw = x1 - x0;
        const int gh = y1 - y0;
        if (gw <= 0 || gh <= 0)
        {
            // 空白码点（如 space）
            GlyphEntry e;
            e.advance = advance * scale;
            e.w = 0; e.h = 0;
            return e;
        }
        std::vector<std::uint8_t> bitmap(static_cast<size_t>(gw * gh));
        stbtt_MakeCodepointBitmap(info, bitmap.data(), gw, gh, gw, scale, scale, static_cast<int>(cp));

        if (pack_x_ + gw + 1 >= kPageSize)
        {
            pack_x_ = 1;
            pack_y_ += pack_row_h_ + 1;
            pack_row_h_ = 0;
        }
        if (pack_y_ + gh + 1 >= kPageSize)
        {
            pages_.emplace_back(static_cast<size_t>(kPageSize * kPageSize), 0);
            pack_x_ = pack_y_ = 1;
            pack_row_h_ = 0;
        }
        GlyphEntry e;
        e.page = static_cast<int>(pages_.size()) - 1;
        e.x = pack_x_; e.y = pack_y_; e.w = gw; e.h = gh;
        e.advance = advance * scale;
        e.xoff = static_cast<float>(x0);
        e.yoff = static_cast<float>(y0);
        auto& page = pages_[static_cast<size_t>(e.page)];
        for (int y = 0; y < gh; ++y)
            for (int x = 0; x < gw; ++x)
                page[static_cast<size_t>((e.y + y) * kPageSize + (e.x + x))] = bitmap[static_cast<size_t>(y * gw + x)];
        pack_x_ += gw + 1;
        pack_row_h_ = std::max(pack_row_h_, gh);
        return e;
    }

    UiFontAtlas::GlyphEntry* UiFontAtlas::EnsureGlyph(char32_t cp, int px) const
    {
        if (px < 4) px = 4;
        if (px > 128) px = 128;
        GlyphKey key{ cp, px };
        auto it = cache_.find(key);
        if (it != cache_.end()) return &it->second;

        GlyphEntry e;
        bool missing = false;
        if (stb_fontinfo_)
        {
            auto* info = static_cast<stbtt_fontinfo*>(stb_fontinfo_);
            const int glyph = stbtt_FindGlyphIndex(info, static_cast<int>(cp));
            if (glyph == 0 && cp != U' ')
            {
                missing = true;
                e = BakePlaceholder(cp, px);
            }
            else
                e = BakeStb(cp, px);
        }
        else
        {
            if (cp > 126)
            {
                missing = true;
                e = BakePlaceholder(cp, px);
            }
            else
                e = BakeBuiltin(cp, px);
        }
        e.placeholder = missing || e.placeholder;
        auto [ins, ok] = cache_.emplace(key, e);
        (void)ok;
        return &ins->second;
    }

    float UiFontAtlas::Advance(char32_t cp, float pixelHeight) const
    {
        const int px = static_cast<int>(pixelHeight + 0.5f);
        return EnsureGlyph(cp, px)->advance;
    }

    bool UiFontAtlas::GetGlyphQuad(char32_t cp, float pixelHeight, float penX, float penY,
                                   UiGlyphQuad& out, UiDiagnostic* diag) const
    {
        const int px = static_cast<int>(pixelHeight + 0.5f);
        const GlyphEntry* g = EnsureGlyph(cp, px);
        out.placeholder = g->placeholder;
        if (g->placeholder && diag)
        {
            diag->severity = UiDiagnostic::Severity::Warning;
            diag->code = "font.glyph_missing";
            diag->message = "missing glyph";
        }
        out.page = g->page;
        out.x0 = penX + g->xoff;
        out.y0 = penY + g->yoff;
        out.x1 = out.x0 + static_cast<float>(g->w);
        out.y1 = out.y0 + static_cast<float>(g->h);
        const float inv = 1.f / static_cast<float>(kPageSize);
        out.u0 = g->x * inv;
        out.v0 = g->y * inv;
        out.u1 = (g->x + g->w) * inv;
        out.v1 = (g->y + g->h) * inv;
        return true;
    }

    Vec2 UiFontAtlas::MeasureText(std::string_view utf8, float pixelHeight, float maxWidthPx) const
    {
        float x = 0.f, y = 0.f, maxX = 0.f;
        const float line = pixelHeight * 1.2f;
        size_t i = 0;
        while (i < utf8.size())
        {
            char32_t cp = 0;
            if (!DecodeUtf8(utf8, i, cp)) break;
            if (cp == U'\n')
            {
                maxX = std::max(maxX, x);
                x = 0.f;
                y += line;
                continue;
            }
            const float adv = Advance(cp, pixelHeight);
            if (maxWidthPx > 0.f && x + adv > maxWidthPx && x > 0.f)
            {
                maxX = std::max(maxX, x);
                x = 0.f;
                y += line;
            }
            x += adv;
        }
        maxX = std::max(maxX, x);
        return { maxX, y + pixelHeight };
    }

    const std::uint8_t* UiFontAtlas::PagePixels(int page) const
    {
        if (page < 0 || page >= static_cast<int>(pages_.size())) return nullptr;
        return pages_[static_cast<size_t>(page)].data();
    }
}
